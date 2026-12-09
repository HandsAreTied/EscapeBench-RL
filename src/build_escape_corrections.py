"""Train rollout의 실제 입력을 재생하고 수집·조합 교정 행동을 검증한다."""
import argparse
from collections import Counter
import copy
from contextlib import redirect_stdout
from datetime import datetime
import io
import json
import os
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import torch
import build_escape_expert as expert
runtime = expert.runtime
DEFAULT_SOURCE = Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/ppo_multienv/20261130_171824_77c711ec')
DEFAULT_EXPERT = Path('/mnt/nas/jaehyun/RL_Project/logs/expert_demonstrations/20261203_151905')


def play(branch, prepared, final, tokenizer):
    response = tokenizer.encode(final + tokenizer.eos_token, add_special_tokens=False)
    decoded = dict(raw_output=final + tokenizer.eos_token, output_without_eos=final,
                   stopped_on_eos=True, stop_token_id=tokenizer.eos_token_id, generation_truncated=False)
    with redirect_stdout(io.StringIO()):
        event = branch.commit(prepared, decoded, response, 0., lambda *a, **k: None)
    return response, event


def candidates(observation, collectibles):
    items, _, bag = expert.public_tables(observation)
    # 도구 이름과 현재 공개 번호만 사용한다. 정답 문자열·미래 장면은 조회하지 않는다.
    for name in items:
        if name in collectibles and name not in bag:
            yield 'click', (name,), f'Collect the visible {name} into the bag before using or combining it.'
    for names, plan in expert.CRAFT_PLANS.items():
        if all(name in bag for name in names):
            yield 'craft', names, plan


def corrected_row(branch, prepared, tokenizer, source, verb, targets, plan, suffix):
    if prepared['selected'].thinking:
        return None
    command = expert.resolve(prepared['observation'], verb, targets)
    final = f'Plan: {plan}\nAction: {command}'
    response, event = play(branch, prepared, final, tokenizer)
    # 후보 선택 후 실제 엔진에서 수집 또는 조합 진척을 확인한 것만 시범으로 채택한다.
    if event['parse_error'] or event['engine_error'] or not (
            event['tools_collected_delta'] > 0 if verb == 'click' else event['key_steps_delta'] > 0):
        return None
    evidence = [expert.quote_evidence(prepared['messages'][0]['content'], line)
                for line in prepared['observation'].splitlines()
                if any((f'{name}:' in line) for name in targets)]
    assert evidence and len(plan) <= 256
    assert len(response) <= prepared['selected'].max_new_tokens
    return dict(id=f'{source["branch_id"]}:{source["turn"]}:{suffix}',
                trajectory_id=source['branch_id'], game=source['game'], turn=event['turn'],
                teacher='cpu_verified_train_correction', category=verb,
                source_turn=source['turn'], source_action=source['action'],
                source_outcome=source['action_outcome'], source_policy_version=source['policy_version'],
                symbolic=dict(verb=verb, targets=list(targets)), evidence=evidence,
                input_messages=prepared['messages'], assistant_target=final,
                prompt_input_ids=prepared['ids'], response_token_ids=response,
                input_ids=prepared['ids']+response, labels=[-100]*len(prepared['ids'])+response,
                thinking=False, event=event)


def build(output, source=DEFAULT_SOURCE, demonstrations=DEFAULT_EXPERT, max_turns=1024, per_game=80):
    torch.set_num_threads(2)
    manifest = json.loads((source/'manifest.json').read_text())
    if source.parent.name != 'ppo_multienv' or manifest['settings']['train_seeds'] != [2701, 2702]:
        raise ValueError('승인된 Train rollout만 사용합니다')
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    demos = [json.loads(line) for line in (demonstrations/'sft.jsonl').open()]
    assert len(demos) == 387 and {r['game'] for r in demos} == set(expert.GAMES)
    collectibles = {game: set() for game in expert.GAMES}
    # 성공 시범에서 실제로 수집한 공개 도구 이름의 목록이다.
    for game in expert.GAMES:
        for path in demonstrations.glob(f'{game}_*.jsonl'):
            for line in path.open():
                row = json.loads(line)
                if row['symbolic']['verb'] == 'click' and row['event']['tools_collected_delta'] > 0:
                    collectibles[game].add(row['symbolic']['targets'][0])
    tokenizer = runtime.base.AutoTokenizer.from_pretrained(runtime.base.goal.verified_snapshot(), local_files_only=True)
    cfg = runtime.base.settings(2048, 2701)
    branches, counts, unique, rows = {}, Counter(), Counter(), []
    replayed = Counter()
    with redirect_stdout(io.StringIO()):
        templates = {g: runtime.fresh_template(g, cfg) for g in expert.GAMES}
    for line in (source/'events.jsonl').open():
        original = json.loads(line)
        if original.get('event') != 'step' or original['turn'] >= max_turns:
            continue
        game, bid = original['game'], original['branch_id']
        # 같은 branch_id로 재시작한 다음 에피소드는 이번 첫 에피소드 교정에 섞지 않는다.
        if replayed[bid] >= max_turns:
            continue
        if game not in expert.GAMES:
            raise ValueError('Test 데이터가 포함됐습니다')
        if bid not in branches:
            branches[bid] = runtime.ScenarioBranch(game, original['seed'], templates[game])
        branch = branches[bid]
        prepared = branch.prepare(tokenizer, cfg)
        assert prepared['messages'] == original['input_messages'], (bid, original['turn'], 'messages')
        assert prepared['ids'] == original['input_token_ids'], (bid, original['turn'], 'tokens')
        if (not prepared['selected'].thinking and counts[game] < per_game and
                original['action_outcome'] in ('target_error', 'no_effect', 'move', 'format_error')):
            for verb, targets, plan in candidates(prepared['observation'], collectibles[game]):
                _, _, bag = expert.public_tables(prepared['observation'])
                key = (game, original['scene_before'], verb, targets, tuple(bag), original['action_outcome'])
                if unique[key] >= 1 or counts[game] >= per_game:
                    continue
                clone = copy.deepcopy(branch)
                cp = clone.prepare(tokenizer, cfg)
                assert cp['messages'] == prepared['messages']
                row = corrected_row(clone, cp, tokenizer, original, verb, targets, plan, str(len(rows)))
                if row is None:
                    continue
                rows.append(row); counts[game] += 1; unique[key] += 1
                # 수집 직후 조합은 교정된 이력에서 생성한다. 원래 잘못된 이력을 이어 붙이지 않는다.
                if verb == 'click' and counts[game] < per_game:
                    after = clone.prepare(tokenizer, cfg)
                    for cv, ct, cplan in candidates(after['observation'], set()):
                        successor = corrected_row(copy.deepcopy(clone), after, tokenizer, original, cv, ct, cplan, f'{len(rows)}_successor')
                        if successor:
                            successor['corrected_parent_id'] = row['id']
                            rows.append(successor); counts[game] += 1
                            break
        assert branch.prepare(tokenizer, cfg)['messages'] == prepared['messages']
        decoded = {k: original[k] for k in ('raw_output','output_without_eos','stopped_on_eos','stop_token_id','generation_truncated')}
        with redirect_stdout(io.StringIO()):
            result = branch.commit(prepared, decoded, original['response_token_ids'], 0., lambda *a, **k: None)
        for key in ('action','feedback','key_steps','tools_collected','scene_before','scene_after','action_outcome','actual_escape','plan_after'):
            assert result[key] == original[key], (bid, original['turn'], key)
        replayed[bid] += 1
        if sum(replayed.values()) % 512 == 0:
            print('replayed', sum(replayed.values()), 'corrections', dict(counts), flush=True)
    if not rows or any(not counts[g] for g in expert.GAMES):
        raise ValueError('두 Train 환경에서 검증된 교정 사례가 필요합니다')
    with (output/'corrections.jsonl').open('x') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')
    with (output/'sft.jsonl').open('x') as f:
        for row in demos+rows:
            # 학습에 필요한 필드와 출처를 유지한다.
            f.write(json.dumps({k:v for k,v in row.items() if k!='event'}, ensure_ascii=False)+'\n')
    report = dict(created_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                  source=str(source), source_sha256=expert.sha(source/'events.jsonl'),
                  expert_source=str(demonstrations), expert_sha256=expert.sha(demonstrations/'sft.jsonl'),
                  exact_replay_counts=dict(replayed), corrections_by_game=dict(counts),
                  correction_commands=dict(Counter(r['symbolic']['verb'] for r in rows)),
                  corrected_successors=sum('corrected_parent_id' in r for r in rows),
                  expert_samples=len(demos), correction_samples=len(rows), total_samples=len(demos)+len(rows),
                  test_used=False, evaluation_rollouts_used=False, synthetic_reasoning=False,
                  scope='수집·조합 교정 + 기존 성공 경로. 독립적인 새 환경 일반화 증거가 아님')
    (output/'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (output/'source').mkdir()
    for p in (Path(__file__), Path(expert.__file__)):
        shutil.copy2(p, output/'source'/p.name)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--max_turns', type=int, default=1024)
    p.add_argument('--per_game', type=int, default=80)
    a = p.parse_args()
    build(a.output, max_turns=a.max_turns, per_game=a.per_game)
