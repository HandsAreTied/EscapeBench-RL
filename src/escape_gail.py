"""Small feature-based adversarial imitation evaluator; no answer/text embeddings.

D=Pr(expert). This is a transition-feature GAIL variant, not canonical raw-state
GAIL: clipped expert log-odds is the imitation reward. Environment reward and
the policy's fixed-reference KL are handled separately by the trainer.
"""
from collections import Counter
from dataclasses import asdict, dataclass, field
import copy
import hashlib
import json
import math
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F

TRAIN_GAMES = ('game1-1-easy', 'game2-1-easy')
EXPERT_ROOT = Path('/mnt/nas/jaehyun/RL_Project/logs/expert_demonstrations/20261203_151905')
VERBS = ('move', 'click', 'apply', 'craft', 'input', 'memo', 'invalid')
FEATURES = tuple('action_'+v for v in VERBS) + (
    'items_available', 'exits_available', 'bag_size', 'scene_visited_before',
    'observation_seen_before', 'same_action_observation_count',
    'same_action_observation_failed', 'destination_seen', 'target_seen_before',
    'listed_targets_valid', 'same_craft_tool', 'scene_changed',
    'public_success', 'public_failure', 'public_collection', 'public_craft',
    'feedback_seen_before',
)
FEATURE_VERSION = 'public_transition_v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def public_tables(observation):
    """Only the numbered public interface; tool/item hidden types are ignored."""
    if 'Possible Actions:' not in observation or 'Tools in Bag:' not in observation:
        raise ValueError('Public observation schema missing')
    actions, bag = observation.split('Possible Actions:', 1)[1].split('Tools in Bag:', 1)
    items, moves = {}, {}
    dest = items
    for line in actions.splitlines():
        if "perform 'move'" in line:
            dest = moves
        match = re.fullmatch(r'<(\d+)> (.+)', line)
        if match:
            dest[int(match[1])] = match[2]
    tools = {int(m[1]): m[2] for m in re.finditer(r'^<(\d+)> ([^:\n]+): .*$', bag, re.M)}
    return items, moves, tools


def action_parts(action, items, moves, tools):
    """No answer strings/numbers reach the discriminator; input is split at last comma."""
    match = re.fullmatch(r'(move|click|apply|craft|input|memo)\((.*)\)', action or '', re.S)
    if not match:
        return 'invalid', (), False, False
    verb, body = match.groups()
    try:
        if verb == 'memo':
            return verb, (), not body.strip(), False
        if verb == 'input':
            text, number = body.rsplit(',', 1)
            index = int(number.strip())
            return verb, (items.get(index, '<missing>'),), bool(text.strip()) and index in items, False
        indices = [int(x.strip()) for x in body.split(',')]
        tables = {'move': (moves,), 'click': (items,), 'apply': (tools, items), 'craft': (tools, tools)}[verb]
        if len(indices) != len(tables):
            return verb, (), False, False
        names = tuple(table.get(i, '<missing>') for i, table in zip(indices, tables))
        valid = all(i in table for i, table in zip(indices, tables))
        return verb, names, valid, verb == 'craft' and indices[0] == indices[1]
    except (ValueError, KeyError):
        return verb, (), False, False


@dataclass
class PublicHistory:
    """Episode-local public history; identities are used for equality, never features."""
    scenes: set = field(default_factory=set)
    observations: set = field(default_factory=set)
    actions: Counter = field(default_factory=Counter)
    failures: set = field(default_factory=set)
    targets: set = field(default_factory=set)
    feedback: set = field(default_factory=set)

    def encode(self, event):
        observation = event['observation']
        items, moves, tools = public_tables(observation)
        # Scene identity comes from public observation, not the engine's world state.
        match = re.search(r"You are in the scene '([^']+)'", observation)
        if not match:
            raise ValueError('Public scene missing')
        scene = match[1]
        action = event.get('action') or ''
        verb, names, valid, same_tool = action_parts(action, items, moves, tools)
        obs_key = hashlib.sha256(observation.encode()).hexdigest()
        # Exact command stays ONLY in history key so a different password attempt
        # is not labeled a repeat; its content is never a network input.
        key = (obs_key, action.strip())
        feedback = event.get('feedback') or ''
        low = feedback.lower()
        success = 'action executed successfully' in low
        failure = bool(event.get('error_type')) or any(t in low for t in (
            'nothing happens', 'nothing happened', 'not work', 'incorrect', 'wrong', 'failed', 'cannot', "can't"))
        destination = names[0] if verb == 'move' and names else ''
        # Cache passage->destination correspondence only after observing successful move.
        known_destination = getattr(self, 'destinations', {}).get((scene, destination))
        values = [float(verb == v) for v in VERBS] + [
            min(len(items), 20)/20, min(len(moves), 20)/20, min(len(tools), 20)/20,
            float(scene in self.scenes), float(obs_key in self.observations),
            min(self.actions[key], 5)/5, float(key in self.failures),
            float(known_destination in self.scenes) if known_destination else 0.,
            float(bool(names) and all((scene, n) in self.targets for n in names)),
            float(valid), float(same_tool),
            float('change to another scene:' in low), float(success), float(failure),
            float('you have just collected' in low),
            float('craft' in low and success and verb == 'craft'),
            float(bool(feedback) and feedback in self.feedback),
        ]
        self.scenes.add(scene); self.observations.add(obs_key); self.actions[key] += 1
        self.targets.update((scene, n) for n in names)
        if failure:
            self.failures.add(key)
        if feedback:
            self.feedback.add(feedback)
        if verb == 'move' and 'Change to another scene: ' in feedback:
            if not hasattr(self, 'destinations'):
                self.destinations = {}
            self.destinations[(scene, destination)] = feedback.split('Change to another scene: ', 1)[1].rstrip('. ')
        if len(values) != len(FEATURES) or not all(math.isfinite(v) for v in values):
            raise ValueError('Invalid GAIL features')
        return values


def load_experts(root=EXPERT_ROOT):
    """A is training; entire B trajectories are held out (not random adjacent turns)."""
    train, holdout, sources = {}, {}, {}
    for game in TRAIN_GAMES:
        for variant, dest in [('A', train), ('B', holdout)]:
            path = Path(root)/f'{game}_{variant}.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if not rows or not rows[-1]['event']['actual_escape']:
                raise ValueError('Expert demonstration must escape')
            history = PublicHistory(); vectors = []
            for turn, row in enumerate(rows):
                if row['game'] != game or row['variant'] != variant or row['turn'] != turn:
                    raise ValueError('Expert game/variant/turn mismatch (Test forbidden)')
                if row['event'].get('game') != game:
                    raise ValueError('Expert event game mismatch')
                vectors.append(history.encode(row['event']))
            dest[game] = torch.tensor(vectors, dtype=torch.float32)
            sources[str(path.resolve())] = digest(path)
    return train, holdout, sources


@dataclass(frozen=True)
class GailConfig:
    hidden: int = 32
    learning_rate: float = .001
    weight_decay: float = .01
    steps: int = 32
    batch_size: int = 64
    scale: float = .1
    logit_clip: float = 5.
    escape: float = 10.
    step_cost: float = .001
    seed: int = 8147

    def __post_init__(self):
        if min(self.hidden, self.steps, self.batch_size) < 1 or self.seed < 0:
            raise ValueError('Invalid GAIL integer settings')
        numbers = (self.learning_rate, self.weight_decay, self.scale, self.logit_clip, self.escape, self.step_cost)
        if not all(math.isfinite(x) for x in numbers) or min(numbers) < 0 or min(self.learning_rate, self.scale, self.logit_clip) <= 0:
            raise ValueError('Invalid GAIL settings')


class GailEvaluator:
    def __init__(self, train, holdout, sources, config=GailConfig()):
        if set(train) != set(TRAIN_GAMES) or set(holdout) != set(TRAIN_GAMES):
            raise ValueError('Train-only expert split required')
        self.config, self.train, self.holdout, self.sources = config, train, holdout, sources
        for dataset in (train, holdout):
            for x in dataset.values():
                if x.ndim != 2 or x.shape[1] != len(FEATURES) or not len(x) or not torch.isfinite(x).all():
                    raise ValueError('Invalid expert features')
        # Independent CPU RNG: discriminator cannot perturb policy generation RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.model = nn.Sequential(nn.Linear(len(FEATURES), config.hidden), nn.Tanh(), nn.Linear(config.hidden, 1))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        self.rng = torch.Generator().manual_seed(config.seed + 1)
        self.version = 0
        self.last_policy_version = -1
        self.last_report = {}
        self.histories = {}

    def encode(self, event, branch_id, episode_id):
        old = self.histories.get(branch_id)
        if old is None or old[0] != episode_id:
            old = (episode_id, PublicHistory()); self.histories[branch_id] = old
        return old[1].encode(event)

    def state_dict(self):
        return copy.deepcopy(dict(config=asdict(self.config), feature_version=FEATURE_VERSION,
            features=FEATURES, sources=self.sources, model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
            rng=self.rng.get_state(), version=self.version, last_policy_version=self.last_policy_version,
            last_report=self.last_report, histories=self.histories))

    def load_state_dict(self, state):
        if (state['config'] != asdict(self.config) or state['feature_version'] != FEATURE_VERSION
                or tuple(state['features']) != FEATURES or state['sources'] != self.sources):
            raise ValueError('GAIL checkpoint features/config/expert sources mismatch')
        self.model.load_state_dict(state['model']); self.optimizer.load_state_dict(state['optimizer'])
        self.rng.set_state(state['rng']); self.version = state['version']
        self.last_policy_version = state['last_policy_version']; self.last_report = copy.deepcopy(state['last_report'])
        self.histories = copy.deepcopy(state['histories'])

    def sample_balanced(self, data):
        n = max(1, self.config.batch_size//len(TRAIN_GAMES))
        return torch.cat([data[g][torch.randint(len(data[g]), (n,), generator=self.rng)] for g in TRAIN_GAMES])

    @torch.no_grad()
    def metrics(self, policy):
        def score(data):
            return {g: float(self.model(x).sigmoid().mean()) for g, x in data.items()}
        return dict(expert_train_probability=score(self.train), expert_holdout_probability=score(self.holdout),
                    policy_fit_probability=score(policy), validation_note='B never fitted; policy scores are in-sample, not held-out accuracy')

    def fit_and_score(self, samples):
        versions = {s['policy_version'] for s in samples}
        if len(versions) != 1 or {s['game'] for s in samples} != set(TRAIN_GAMES):
            raise ValueError('One policy version and both Train games required')
        policy_version = versions.pop()
        # Ready checkpoints already contain the fitted evaluator and rewards.
        if policy_version == self.last_policy_version:
            if not all(s.get('gail_version') == self.version for s in samples):
                raise ValueError('Partially relabeled ready rollout')
            return dict(self.last_report, reused_ready=True)
        if policy_version != self.last_policy_version + 1:
            raise ValueError('Nonconsecutive GAIL policy version')
        policy = {g: torch.tensor([s['gail_features'] for s in samples if s['game'] == g], dtype=torch.float32) for g in TRAIN_GAMES}
        if any(x.shape[1] != len(FEATURES) or not torch.isfinite(x).all() for x in policy.values()):
            raise ValueError('Invalid policy features')
        before = [p.detach().clone() for p in self.model.parameters()]
        losses = []
        self.model.train()
        for _ in range(self.config.steps):
            expert = self.model(self.sample_balanced(self.train)).flatten()
            agent = self.model(self.sample_balanced(policy)).flatten()
            loss = .5*(F.binary_cross_entropy_with_logits(expert, torch.ones_like(expert))
                       + F.binary_cross_entropy_with_logits(agent, torch.zeros_like(agent)))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite discriminator loss')
            self.optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            self.optimizer.step(); losses.append(float(loss.detach()))
        self.optimizer.zero_grad(set_to_none=True); self.model.eval()
        self.version += 1; self.last_policy_version = policy_version
        with torch.no_grad():
            logits = self.model(torch.tensor([s['gail_features'] for s in samples])).flatten()
            for sample, logit in zip(samples, logits.tolist()):
                imitation = self.config.scale * max(-self.config.logit_clip, min(self.config.logit_clip, logit))
                sample['environment_reward'] = sample['reward']
                sample['environment_reward_components'] = sample['reward_components']
                sample['reward_components'] = dict(gail=imitation, escape=self.config.escape if sample['terminal'] else 0., step_cost=-self.config.step_cost)
                sample['reward'] = sum(sample['reward_components'].values())
                sample['gail_version'] = self.version; sample['gail_logit'] = logit
        self.last_report = dict(version=self.version, policy_version=policy_version, optimizer_steps=len(losses),
            loss=losses[-1], parameter_delta_l2=sum(float((a.detach()-b).square().sum()) for a,b in zip(self.model.parameters(),before))**.5,
            reward_min=min(s['reward'] for s in samples), reward_max=max(s['reward'] for s in samples),
            logit_clipped_fraction=float((logits.abs() > self.config.logit_clip).float().mean()), **self.metrics(policy))
        return dict(self.last_report, reused_ready=False)
