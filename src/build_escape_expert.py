"""Train 네 경로를 실제 Branch·토크나이저·메모·파서로 CPU 재생한다.

모델 가중치를 읽지 않는다. 사람이 설계한 경로의 시범이며 자율 Expert나 최단 경로가 아니다.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
from zoneinfo import ZoneInfo

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import torch
import play_escape_qwen35_9b_batch_scenarios as runtime

ROOT = Path(__file__).resolve().parents[1]
GAMES = ('game1-1-easy', 'game2-1-easy')
S1 = dict(L='living room', K='dining room and kitchen', B='bedroom', T='telephone cabinet close-up',
          X='toolbox close-up', C='cardboard box close-up', W='bathroom', M='mirror close-up',
          V='ventilation fan close-up', DT='dining table close-up', ST='cabinet above stove close-up',
          LC='left cabinet close-up', RC='right cabinet close-up', AS='cabinet above sink close-up',
          SK='sink close-up', S='study', WA='wall close-up', P='photo close-up', D='desk close-up', LK='locker close-up')
S2 = dict(E='letter', EN='apartment entrance', H='apartment hallway', CL='cloakroom', HC='hallway cabinet',
          CO='corridor', WM='world map', S='study room', U='utility room', U2='utility room 2', B='bathroom', SA='sanctum')
# 공개된 방향 명칭이다. 엔진의 숨은 장면 가시성으로 목적지를 선택하지 않는다.
DIRECTIONS = {('E','EN'):'Start the game', ('EN','H'):'Enter the apartment',
 ('H','CL'):'Turn left', ('H','HC'):'Turn right', ('H','CO'):'Go straight',
 ('CL','H'):'Turn right', ('HC','H'):'Turn left', ('CO','WM'):'Turn left',
 ('WM','CO'):'Back to the corridor', ('CO','S'):'Go straight', ('CO','H'):'Go back',
 ('CO','B'):'Go to bathroom', ('B','CO'):'Go back', ('S','U'):'Turn left',
 ('S','U2'):'Turn right', ('S','CO'):'Go back', ('U','S'):'Turn right',
 ('U2','S'):'Turn left', ('U','SA'):'Go to the sanctum'}


# 공개된 물성에 근거한 가설이다. 내부 apply_to/wait_for나 미래 결과를 설명하지 않는다.
APPLICATION_PLANS = {
 ('hairpin','drawer'): 'The drawer needs prying. Try the hard metal hairpin as a narrow pry tool.',
 ('carving knife','cardboard box'): 'The sealed box needs something sharp. Try the carving knife.',
 ('door handle','bathroom door'): 'The bathroom door is missing a handle. Attach the collected door handle.',
 ('plunger','garbage'): 'Use the drain-clearing plunger on the garbage blocking the sink.',
 ('study key','left door to the study'): 'The key is tagged study. Try it in the locked study door.',
 ('screwdriver','ventilation fan'): 'The fan is held by screws. Use the screwdriver to remove them.',
 ('fuse','desk lamp'): 'The lamp has a broken wire. Try the fuse, described as connecting broken things.',
 ('locker key','locked locker door'): 'Try the key tagged locker in the locked locker door.',
 ('hammer','study wall'): 'The wall appears hollow. Try the assembled hammer to inspect behind it.',
 ('flashlight','study wall'): 'The opened wall cavity is dark. Illuminate it with the powered flashlight.',
 ('bronze key','apartment door'): 'The door has a bronze keyhole. Try the bronze key.',
 ('bronze key','locker'): 'The locker also has a bronze keyhole. Try the retained bronze key.',
 ('crowbar','a painting'): 'The painting is loose with something behind it. Try prying it away with the crowbar.',
 ('picklock','bathroom door'): 'The rusty lock resists a normal key. Try the thin picklock.',
 ('shoelaces','sewer'): 'The sewer object is beyond hand reach. Try retrieving it with the hook on the long shoelaces.',
 ('screwdriver','drawer of the cabinet'): 'The drawer handle has a screw. Use the screwdriver.',
 ('golden key','suitcase'): 'The suitcase has a golden keyhole. Try the golden key.',
 ('connector','tool box'): 'The box needs multiple tools. Try the connector as an anchor for a long tool.',
 ('lever','tool box'): 'The box still needs a tool. Try the strong lever with the anchor already applied.',
 ('cylindrical key','locked box'): 'The box has a round keyhole. Try the cylindrical key with a round end.',
 ('sim card','phone'): 'The phone shows no signal. Try installing the SIM card before using it.',
 ('gem','Cthulhu ornament'): "Try fitting the tiny gem into the ornament's tiny slot.",
 ('round key','tellurion'): "Match the key's triangular head to the tellurion's triangular hole.",
 ('tap','pipe'): 'The pipe is missing a part. Try attaching the tap.',
}
CRAFT_PLANS = {
 ('flashlight','battery'): 'The flashlight has no power and the battery is usable. Combine them.',
 ('hammer','hammer handle'): 'The hammer is only a head. Attach the collected hammer handle.',
 ('shoelaces','hook'): 'Tie the hook to the long, strong shoelaces to make a retrieval tool.',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def public_tables(observation):
    """현재 공개 관찰에 표시된 번호만 사용한다."""
    actions, bag = observation.split('Possible Actions:', 1)[1].split('Tools in Bag:', 1)
    items, moves = {}, {}
    dest = items
    for line in actions.splitlines():
        if "perform 'move'" in line:
            dest = moves
        match = re.fullmatch(r'<(\d+)> (.+)', line)
        if match:
            dest[match[2]] = int(match[1])
    tools = {m[2]: int(m[1]) for m in re.finditer(r'^<(\d+)> ([^:\n]+): .*$', bag, re.M)}
    return items, moves, tools


def quote_evidence(text, needle):
    pos = text.find(needle)
    if pos < 0:
        raise ValueError(f'Missing evidence in actual model input: {needle!r}')
    return dict(quote=needle, start=pos, end=pos + len(needle))


def resolve(observation, verb, targets):
    items, moves, tools = public_tables(observation)
    if verb == 'memo':
        return 'memo()'
    if verb == 'move':
        return f'move({moves[targets[0]]})'
    if verb == 'click':
        return f'click({items[targets[0]]})'
    if verb == 'apply':
        return f'apply({tools[targets[0]]}, {items[targets[1]]})'
    if verb == 'craft':
        return f'craft({tools[targets[0]]}, {tools[targets[1]]})'
    if verb == 'input':
        return f'input({json.dumps(targets[0])}, {items[targets[1]]})'
    raise ValueError(verb)


class Demonstration:
    def __init__(self, game, variant, tokenizer):
        if game not in GAMES or variant not in ('A', 'B'):
            raise ValueError('Only the two Train scenarios and authored variants are permitted')
        self.game, self.variant, self.tokenizer = game, variant, tokenizer
        self.cfg = runtime.base.settings(2048, 3601 if variant == 'A' else 3602)
        with redirect_stdout(io.StringIO()):
            self.branch = runtime.ScenarioBranch(game, self.cfg.seed, runtime.fresh_template(game, self.cfg))
        self.branch.id = f'{game}_expert_{variant}'
        self.alias = S1 if game == GAMES[0] else S2
        self.place = 'L' if game == GAMES[0] else 'E'
        self.rows, self.gates, self.carry = [], [], ''
        self.goal, self.goal_evidence = '', ()
        self.first_observed = {}

    def prepare(self):
        p = self.branch.prepare(self.tokenizer, self.cfg)
        scene = re.search(r"You are in the scene '([^']+)'", p['observation'])[1]
        if scene != self.alias[self.place]:
            raise AssertionError((scene, self.place))
        self.first_observed.setdefault(scene, self.branch.episode.turn)
        return p

    def emit(self, verb, *targets, plan=None, evidence=(), prepared=None, category=None, derived=None):
        p = prepared or self.prepare()
        text = p['messages'][0]['content']
        # 대상의 가용성과 도구 선택의 의미적 타당성은 별개로 검토한다.
        grounding = [quote_evidence(text, x) for x in evidence]
        if verb in ('click','apply','craft','input'):
            names = targets[1:] if verb=='input' else targets
            for name in names:
                lines = [line for line in p['observation'].splitlines()
                         if re.search(r'(?:there is |^<\d+> )'+re.escape(name)+r':',line)]
                if not lines: raise ValueError(('Missing public target description',name))
                grounding.extend(quote_evidence(text,line) for line in lines)
        if self.carry:
            grounding.append(quote_evidence(text, self.carry))
        if self.goal:
            if self.goal in text:
                grounding.append(quote_evidence(text,self.goal))
            else:
                grounding.extend(quote_evidence(text,x) for x in self.goal_evidence)
        command = resolve(p['observation'], verb, targets)
        if plan is None:
            if verb == 'move': plan = f'Follow the listed passage: {targets[0]}.'
            elif verb == 'click':
                if targets[0] in ('telephone cabinet','photo_3','garbage','bathroom door','left door to the study'):
                    plan = f'Inspect or open {targets[0]} using its currently observed state; check what becomes accessible.'
                else:
                    plan = f'Collect the visible {targets[0]} before leaving, so it is available for later puzzles.'
            elif verb == 'apply':
                if targets[0].startswith('shard_'):
                    plan = 'The mirror has missing pieces. Fit this collected reflecting shard into it.'
                elif targets[0].startswith('fragment '):
                    plan = 'The curved fragment fits a round slot. Try it in the visible safe groove.'
                else:
                    plan = APPLICATION_PLANS[tuple(targets)]
            elif verb == 'craft': plan = CRAFT_PLANS[tuple(targets)]
            else: raise ValueError('An explicit plan is required')
        if self.goal: plan = self.goal + ' ' + plan
        if self.carry: plan = self.carry + ' ' + plan
        if len(plan) > 256: raise ValueError(('Plan too long', len(plan), plan))
        final = f'Plan: {plan}\nAction: {command}'
        # ON 예시를 채우기 위해 추론문을 합성하지 않는다.
        if p['selected'].thinking:
            raise ValueError('Natural ON turn requires separately authored, validated training handling')
        response = self.tokenizer.encode(final + self.tokenizer.eos_token, add_special_tokens=False)
        if len(response) > p['selected'].max_new_tokens: raise ValueError('Output budget exceeded')
        decoded = dict(raw_output=final + self.tokenizer.eos_token, output_without_eos=final,
                       stopped_on_eos=True, stop_token_id=self.tokenizer.eos_token_id, generation_truncated=False)
        with redirect_stdout(io.StringIO()):
            event = self.branch.commit(p, decoded, response, 0., lambda *a, **k: None)
        if event['parse_error'] or event['engine_error'] or event['action_outcome'] in ('format_error','target_error','no_effect'):
            raise AssertionError((self.branch.id, event['turn'], command, event['feedback']))
        row = dict(id=f'{self.branch.id}:{event["turn"]}', trajectory_id=self.branch.id,
                   game=self.game, variant=self.variant, turn=event['turn'],
                   category=category or ('navigation' if verb=='move' else 'memory' if verb=='memo' else 'interaction'),
                   symbolic=dict(verb=verb, targets=list(targets)), evidence=grounding, derivation=derived,
                   teacher='authored_static_expert', input_messages=p['messages'], assistant_target=final,
                   prompt_input_ids=p['ids'], response_token_ids=response,
                   input_ids=p['ids']+response, labels=[-100]*len(p['ids'])+response,
                   prompt_sha256=event['prompt_sha256'], thinking=event['thinking'],
                   selected_generation_budget=p['selected'].max_new_tokens,
                   event={k:v for k,v in event.items() if k not in ('input_messages','input_token_ids','response_token_ids')})
        self.rows.append(row)
        return event

    def move(self, *places):
        for dest in places:
            p = self.prepare()
            _, moves, _ = public_tables(p['observation'])
            if self.game == GAMES[1]:
                label = DIRECTIONS[self.place, dest]
            else:
                target = self.alias[dest]
                candidates = [s for s in moves if re.sub(r'^(?:Back to the |To the )', '', s).removesuffix(' after unlocking') == target]
                if len(candidates) != 1: raise ValueError((self.place, dest, moves))
                label = candidates[0]
            # 방향만 공개된 통로 뒤의 미관찰 장면명을 Plan에 미리 쓰지 않는다.
            self.emit('move', label, evidence=(label,), prepared=p)
            self.place = dest

    def click(self, name):
        self.emit('click', name, evidence=(name,))

    def apply(self, tool, item):
        self.emit('apply', tool, item, evidence=(tool, item))
        if item in ('locked locker door','Cthulhu ornament'):
            self.goal, self.goal_evidence = '', ()

    def craft(self, one, two):
        self.emit('craft', one, two, evidence=(one, two))

    def need_memory(self, label, needles, intent):
        p = self.prepare()
        text = p['messages'][0]['content']
        missing = [s for s in needles if s not in text]
        start = self.branch.episode.turn
        if missing:
            # 과거 관찰 여부만 감사하며 이 감사용 기록을 모델 입력에 추가하지 않는다.
            seen = '\n'.join(r['event']['observation'] for r in self.rows)
            for needle in missing:
                if needle not in seen: raise ValueError(('Requested unobserved memory', needle))
            pages_seen = set()
            for _ in range(64):
                # 조회 전 Plan에는 아직 복원하지 못한 정답/위치를 넣지 않는다.
                event = self.emit('memo', plan=intent, prepared=p, category='memory')
                page = (event['memo_page'], event['memo_pages'])
                p = self.prepare()
                text = p['messages'][0]['content']
                if all(s in text for s in needles): break
                if page in pages_seen: raise ValueError(('Full memory cycle without evidence', label))
                pages_seen.add(page)
            else: raise ValueError('Memory query cap reached')
        self.gates.append(dict(label=label, start_turn=start, end_turn=self.branch.episode.turn,
                               queries=self.branch.episode.turn-start, required=list(needles),
                               available_in_input=all(s in text for s in needles)))
        return p

    def code(self, kind, target):
        p = self.prepare()
        text = p['messages'][0]['content']
        if kind == 'mirror':
            m = re.search(r'\bcs\d{3}\b', text)
            if not m: raise ValueError('Mirror code absent')
            code, evidence, derivation = m[0], (m[0],), None
        elif kind == 'safe':
            self.need_memory('M12', ('AMDG',), 'Recover the earlier letter-order clue, then combine it with the observed wall mapping.')
            p = self.prepare(); text = p['messages'][0]['content']
            mapping = {a:b for a,b in re.findall(r'([ADGM])\s*=\s*(\d)', text)}
            if set(mapping) != set('ADGM'): raise ValueError(('Wall mapping absent from actual input', mapping))
            code = ''.join(mapping[c] for c in 'AMDG')
            evidence = ('AMDG',) + tuple(re.search(fr'{c}\s*=\s*{mapping[c]}', text)[0] for c in 'AMDG')
            derivation = dict(operation='substitute_in_observed_order', order='AMDG', mapping=mapping, result=code)
        elif kind == 'exit':
            m = re.search(r'\b\d{9}\b', text)
            if not m: raise ValueError('Exit code absent')
            code, evidence, derivation = m[0], (m[0],), None
        else:
            # YAML 정답 필드 대신 현재 가방의 단서 설명에서 문자열을 읽는다.
            clue, length = {'safe2':('scrip 2',6), 'phone':('credential',5), 'box2':('paper 2',6)}[kind]
            bag = p['observation'].split('Tools in Bag:',1)[1]
            line = re.search(r'^<\d+> '+re.escape(clue)+r': (.+)$',bag,re.M)
            if not line: raise ValueError(('Missing collected clue',clue))
            m = re.search(r'\b\d{'+str(length)+r'}\b',line[1])
            if not m: raise ValueError(('Clue lacks expected code',line[1]))
            code, evidence, derivation = m[0], (line[0],), None
        self.emit('input', code, target, plan=f'Try the observed or derived code {code} on {target}; check the feedback.',
                  evidence=(*evidence,target), prepared=p, derived=derivation, category='clue_use')
        self.carry = ''
        self.goal, self.goal_evidence = '', ()

    def keep(self, sentence, evidence):
        """관찰한 사실을 다음 Plan에 보존한다. 과거 이력은 수정하지 않는다."""
        p = self.prepare();text=p['messages'][0]['content']
        for x in evidence: quote_evidence(text,x)
        # 보존할 문자열은 실제 입력에 있어야 한다. 암호 도출은 code()에서 한다.
        quote_evidence(text,sentence)
        self.carry = sentence


def route11(d):
    def kitchen(order, drain=False):
        for scene,tool in order:
            d.move(scene)
            if tool: d.click(tool)
            if scene=='SK' and drain:
                d.apply('plunger','garbage');d.click('garbage');d.click('study key')
            d.move('K')
        d.craft('flashlight','battery')
    def bedroom_inspect():
        d.click('hammer handle');d.move('X','B','C','B')
    def telephone():
        d.click('telephone cabinet');d.move('T');d.click('hairpin');d.apply('hairpin','drawer');d.click('carving knife');d.move('L','B','C')
        d.apply('carving knife','cardboard box');d.click('door handle');d.move('B');d.apply('door handle','bathroom door');d.click('bathroom door');d.move('W')
        d.click('plunger');d.move('M','W','V','W','B','L','K')
    if d.variant=='A':
        d.move('K');kitchen([('DT','shard_1'),('ST','flashlight'),('RC','battery'),('AS','shard_2'),('SK',None),('LC',None)])
        d.move('L','B');bedroom_inspect();d.move('L');telephone()
        d.move('SK');d.apply('plunger','garbage');d.click('garbage');d.click('study key');d.move('K')
    else:
        d.move('B');bedroom_inspect();d.move('L');telephone()
        kitchen([('AS','shard_2'),('RC','battery'),('ST','flashlight'),('LC',None),('DT','shard_1'),('SK',None)],True)
    d.move('L');d.apply('study key','left door to the study');d.click('left door to the study');d.move('S')
    if d.variant=='A':
        d.move('P');d.click('photo_3');d.click('shard_3');d.move('WA','S','D','S','LK');d.click('shard_4');d.move('S')
    else:
        d.move('LK');d.click('shard_4');d.move('S','D','S','WA','P');d.click('photo_3');d.click('shard_3');d.move('WA','S')
    d.move('L','B','W','M')
    for s in (range(1,5) if d.variant=='A' else range(4,0,-1)):d.apply(f'shard_{s}','mirror')
    d.keep('cs546',('cs546',));d.move('W','B','X');d.code('mirror','toolbox');d.click('screwdriver');d.click('fuse')
    d.move('B','W','V');d.apply('screwdriver','ventilation fan');d.click('locker key')
    d.need_memory('M11',('locked locker door',), 'Recover the previously observed locked locker location for this tagged key.')
    d.goal='Return to the recorded locked locker; try the locker key.'
    d.goal_evidence=('locked locker door','locker key')
    d.move('W','B','L','S')
    def hammer():
        d.move('LK');d.apply('locker key','locked locker door');d.click('hammer');d.craft('hammer','hammer handle');d.move('S','WA')
        d.apply('hammer','study wall');d.apply('flashlight','study wall')
    if d.variant=='A':
        d.move('D');d.apply('fuse','desk lamp');d.move('S');hammer()
        # 과거 문자 순서를 조회하는 동안 숫자 대응을 유지하며 이력을 삭제하지 않는다.
        p=d.prepare();text=p['messages'][0]['content']
        match=re.search(r'A\s*=\s*4[^\n]*D\s*=\s*1[^\n]*G\s*=\s*3[^\n]*M\s*=\s*7',text)
        if not match: raise ValueError('Observed mapping not found')
        d.keep(match[0],(match[0],));d.need_memory('M12-order',('AMDG',),'Recover the earlier letter-order clue from recorded observations.')
        d.goal='Use the observed AMDG order with the wall mapping for the safe.'
        d.goal_evidence=('AMDG',match[0])
        d.move('S','L','K','LC');d.code('safe','safe')
    else:
        hammer();p=d.prepare();text=p['messages'][0]['content']
        match=re.search(r'A\s*=\s*4[^\n]*D\s*=\s*1[^\n]*G\s*=\s*3[^\n]*M\s*=\s*7',text)
        if not match: raise ValueError('Observed mapping not found')
        d.keep(match[0],(match[0],));d.move('S','D');d.apply('fuse','desk lamp');d.move('S','L','K','LC');d.code('safe','safe')
    p=d.prepare();text=p['messages'][0]['content'];code=re.search(r'\b\d{9}\b',text)[0]
    d.keep(code,(code,));d.move('K','L');d.code('exit','right door to the exit')


def route21(d):
    def cloak():
        d.move('CL');d.click('fragment 1');d.click('shoelaces');d.apply('bronze key','locker');d.click('crowbar');d.move('H')
    def hook():d.move('HC');d.click('hook');d.move('H')
    def utility(paint):
        d.move('U');d.click('fragment 2');d.click('scrip 2')
        if paint:d.apply('crowbar','a painting')
        d.move('S')
    def utility2(open_safe):
        d.move('U2');d.click('screwdriver');d.click('scrip')
        if open_safe:d.code('safe2','safe 2');d.click('picklock')
        d.move('S')
    def toolbox():
        d.apply('connector','tool box');d.apply('lever','tool box');d.click('paper 2')
    d.move('EN');d.click('bronze key');d.apply('bronze key','apartment door');d.move('H')
    if d.variant=='A':
        cloak();hook();d.move('CO','WM','CO','S');utility(True);utility2(True)
    else:
        d.move('CO','WM','CO','S');utility2(False);utility(False);d.move('CO','H');hook();cloak();d.move('CO','S','U2');d.code('safe2','safe 2');d.click('picklock');d.move('S')
    d.move('CO');d.apply('picklock','bathroom door');d.move('B');d.click('golden key');d.click('fragment 3');d.click('connector')
    d.craft('shoelaces','hook');d.apply('shoelaces','sewer');d.click('cylindrical key');d.apply('screwdriver','drawer of the cabinet');d.click('lever')
    d.move('CO');d.apply('golden key','suitcase');d.click('fragment 4');d.click('credential');d.move('S')
    if d.variant=='A':toolbox()
    d.move('U')
    if d.variant=='B':d.apply('crowbar','a painting')
    d.apply('cylindrical key','locked box');d.click('sim card');d.apply('sim card','phone');d.code('phone','phone')
    for name in ['fragment 1','fragment 2','fragment 3','fragment 4']:d.apply(name,'safe')
    d.click('gem')
    d.need_memory('M21',('Cthulhu ornament','tiny slot'), 'Find a previously observed small slot that could fit the gem in recorded observations.')
    d.goal='Return to the recorded Cthulhu ornament; its tiny slot may fit the gem.'
    d.goal_evidence=('Cthulhu ornament','tiny slot','gem')
    d.move('S')
    if d.variant=='B':toolbox()
    d.move('CO','H','CL');d.apply('gem','Cthulhu ornament')
    # 알려진 통로를 순회한다. 숨은 비밀방 가시성을 목적지 선택에 사용하지 않는다.
    d.goal='After using the gem, recheck known passages for a newly opened route.'
    d.goal_evidence=('Cthulhu ornament','gem')
    d.move('H','HC','H','CO','WM','CO','B','CO','S','U2','S','U','SA')
    d.goal, d.goal_evidence = '', ()
    d.code('box2','locked box 2');d.click('round key');d.apply('round key','tellurion');d.click('tap');d.apply('tap','pipe')


def validate_replay(rows, tokenizer):
    first=rows[0];cfg=runtime.base.settings(2048,3601 if first['variant']=='A' else 3602)
    with redirect_stdout(io.StringIO()):
        b=runtime.ScenarioBranch(first['game'],cfg.seed,runtime.fresh_template(first['game'],cfg))
    b.id=first['trajectory_id']
    for row in rows:
        p=b.prepare(tokenizer,cfg)
        if p['messages']!=row['input_messages'] or p['ids']!=row['prompt_input_ids']:raise AssertionError('Replay input mismatch')
        if hashlib.sha256(p['prompt'].encode()).hexdigest()!=row['prompt_sha256']:raise AssertionError('Prompt hash mismatch')
        text=p['messages'][0]['content']
        for e in row['evidence']:
            if text[e['start']:e['end']]!=e['quote']:raise AssertionError('Evidence mismatch')
        if resolve(p['observation'],row['symbolic']['verb'],row['symbolic']['targets'])!=row['assistant_target'].split('\nAction: ',1)[1]:raise AssertionError('Action mapping mismatch')
        target=row['assistant_target'];ids=tokenizer.encode(target+tokenizer.eos_token,add_special_tokens=False)
        if ids!=row['response_token_ids'] or row['labels']!=[-100]*len(p['ids'])+ids or row['input_ids']!=p['ids']+ids:raise AssertionError('SFT mask mismatch')
        derived=row.get('derivation')
        derived_code=None
        if derived:
            if derived['operation']!='substitute_in_observed_order':raise AssertionError('Unknown derivation')
            quote_evidence(text,derived['order'])
            for letter,digit in derived['mapping'].items():
                if not re.search(re.escape(letter)+r'\s*=\s*'+re.escape(digit),text):raise AssertionError('Missing mapping evidence')
            derived_code=''.join(derived['mapping'][c] for c in derived['order'])
            if derived_code!=derived['result'] or row['symbolic']['targets'][0]!=derived_code:raise AssertionError('Bad derivation')
        for code in re.findall(r'\b(?:[A-Za-z]{2})?\d{3,}\b',target):
            if code not in text and code!=derived_code:raise AssertionError(('Ungrounded code in target',code))
        decoded=dict(raw_output=target+tokenizer.eos_token,output_without_eos=target,
                     stopped_on_eos=True,stop_token_id=tokenizer.eos_token_id,generation_truncated=False)
        with redirect_stdout(io.StringIO()):event=b.commit(p,decoded,ids,0.,lambda *a,**k:None)
        for k in ['action','feedback','scene_before','scene_after','key_steps','tools_collected','actual_escape','plan_after','action_outcome']:
            if event[k]!=row['event'][k]:raise AssertionError(('Replay result mismatch',k))
    if not rows[-1]['event']['actual_escape']:raise AssertionError('No actual escape')
    return dict(passed=True,turns=len(rows),actual_escape=True,exact_input_feedback_state_replay=True)


def build(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    tokenizer=runtime.base.AutoTokenizer.from_pretrained(runtime.base.goal.verified_snapshot(),local_files_only=True)
    sources=list((ROOT/'src').glob('*.py'))+list((ROOT/'EscapeBench/src/env').glob('*.py'))
    sources += [ROOT/'tests/test_escape_expert.py']
    sources += [ROOT/'EscapeBench/data'/f'{game}.yaml' for game in GAMES]
    sources += [ROOT/'docs'/name for name in ['EXPERT_GAME1_1_DESIGN.md','EXPERT_GAME2_1_DESIGN.md','EXPERT_DESIGN_REVIEW.md']]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
    for p in sources:
        dest=out/'source'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    results=[];all_rows=[]
    try:
        for game in GAMES:
            for variant in ('A','B'):
                d=Demonstration(game,variant,tokenizer)
                try:
                    (route11 if game==GAMES[0] else route21)(d)
                    d.prepare() # 턴을 추가하지 않고 최종 장면을 확인한다.
                    expected=runtime.base.SCENARIOS[game][3]
                    assert d.rows[-1]['event']['actual_escape'] and d.rows[-1]['event']['key_steps']==expected
                    assert len(d.first_observed)==(20 if game==GAMES[0] else 12)
                    replay=validate_replay(d.rows,tokenizer)
                    result=dict(game=game,variant=variant,turns=len(d.rows),
                        game_actions=sum(r['symbolic']['verb']!='memo' for r in d.rows),
                        memo_queries=sum(r['symbolic']['verb']=='memo' for r in d.rows),memory_gates=d.gates,
                        key_steps=expected,actual_escape=True,scenes=list(d.first_observed),
                        outcomes=dict(Counter(r['event']['action_outcome'] for r in d.rows)),
                        max_input_tokens=max(len(r['prompt_input_ids']) for r in d.rows),
                        max_output_tokens=max(len(r['response_token_ids']) for r in d.rows),replay=replay)
                    results.append(result);all_rows.extend(d.rows)
                    print(json.dumps(result,ensure_ascii=False),flush=True)
                finally:
                    with (out/f'{game}_{variant}.jsonl').open('w') as f:
                        for row in d.rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        assert all(sha(ROOT/name)==digest for name,digest in hashes.items()),'Source changed during construction'
        with (out/'sft.jsonl').open('w') as f:
            for r in all_rows:
                f.write(json.dumps({k:r[k] for k in ['id','trajectory_id','game','variant','turn','thinking',
                    'input_messages','assistant_target','prompt_input_ids','response_token_ids','input_ids','labels']},ensure_ascii=False)+'\n')
        with (out/'trajectories.txt').open('w') as f:
            for r in all_rows:
                e=r['event']
                f.write(f"[{r['trajectory_id']} turn={r['turn']} scene={e['scene_before']}]\n{r['assistant_target']}\nFeedback: {e['feedback']}\nProgress: {e['key_steps']}; escape={e['actual_escape']}\n\n")
        manifest=dict(protocol='expert_cpu_demonstrations_v1',created_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
            status='validated',model=runtime.base.goal.MODEL_ID if hasattr(runtime.base.goal,'MODEL_ID') else 'Qwen/Qwen3.5-9B',
            tokenizer_snapshot=str(runtime.base.goal.verified_snapshot()),settings=vars(runtime.base.settings(2048,0)),
            source_sha256=hashes,train_games=list(GAMES),test_used=False,model_weights_loaded=False,gpu_used=False,
            total_samples=len(all_rows),results=results,
            thinking_on_samples=sum(r['thinking'] for r in all_rows),
            memo_samples=sum(r['symbolic']['verb']=='memo' for r in all_rows),
            reward_usage='Existing Branch reward is diagnostic metadata only; SFT labels supervise Plan+Action, not reward.',
            instruction_sha256={str(on):hashlib.sha256(runtime.batch.plan_instruction(on).encode()).hexdigest() for on in (False,True)},
            limitations=['Authored successful routes; not an autonomous expert or proof of optimality.',
                         'Evidence spans validate availability, not the unique correctness of semantic hypotheses.',
                         'No real-model failure corrections yet; no SFT training executed.',
                         'Only naturally occurring thinking modes are represented; no fabricated reasoning traces.'])
        manifest['artifacts_sha256']={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.jsonl','.txt')}
        (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        print('VALIDATED',out,flush=True)
    except Exception as e:
        (out/'failed.json').write_text(json.dumps(dict(error=repr(e),completed=results),ensure_ascii=False,indent=2))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    build(parser.parse_args().output)
