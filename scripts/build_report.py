# /// script
# requires-python = ">=3.11"
# dependencies = ["python-pptx==1.0.2", "reportlab==4.4.3", "pymupdf==1.26.4", "matplotlib==3.10.8"]
# ///
"""Build editable PPTX and matching PDF from validated project results."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import fitz

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports'
W,H=960,540
INK='#26354B';MUTED='#667386';TEAL='#297F86';PAPER='#F7F9FC';LINE='#DFE5EC'
COLORS={'Baseline':'#297F86','PPO':'#8A639C','SFT':'#CA784E','SFT+GAIL-PPO':'#4F658A'}
T_CRITICAL_DF3=3.182446305284263


def wrap(text,width,size,bold=False):
    font='NG-Bold' if bold else 'NG'
    output=[]
    for paragraph in str(text).split('\n'):
        if not paragraph:output.append('');continue
        line=''
        for char in paragraph:
            candidate=line+char
            if pdfmetrics.stringWidth(candidate,font,size)>width and line:
                # Prefer the most recent word boundary when it does not create a tiny line.
                cut=line.rfind(' ')
                if cut>len(line)*.55:
                    output.append(line[:cut]);line=line[cut+1:]+char
                else:output.append(line);line=char
            else:line=candidate
        output.append(line)
    return output


class Slide:
    def __init__(self,section,title,source=''):
        self.elements=[];self.title=title;self.source=source
        self.rect(0,0,W,H,'#FFFFFF')
        self.rect(0,0,9,H,TEAL)
        self.text(42,25,876,section.upper(),11,color=TEAL,bold=True)
        self.text(42,54,876,title,27,bold=True)
        self.rect(42,110,876,1,LINE)
    def rect(self,x,y,w,h,color):
        self.elements.append(dict(type='rect',x=x,y=y,w=w,h=h,color=color))
    def text(self,x,y,w,text,size=17,color=INK,bold=False,height=None):
        lines=wrap(text,w,size,bold);h=len(lines)*size*1.35
        if height is not None and h>height+.1:raise ValueError(f'Text overflow on {self.title}: {text[:60]} ({h}>{height})')
        if y+h>503:raise ValueError(f'Text exceeds content area: {self.title} {text[:50]}')
        self.elements.append(dict(type='text',x=x,y=y,w=w,h=h,text=str(text),lines=lines,size=size,color=color,bold=bold))
        return h
    def image(self,path,x=30,y=128,w=900,h=300):
        iw,ih=Image.open(path).size;scale=min(w/iw,h/ih);dw,dh=iw*scale,ih*scale
        self.elements.append(dict(type='image',x=x+(w-dw)/2,y=y+(h-dh)/2,w=dw,h=dh,path=str(Path(path).relative_to(ROOT))))
    def bullets(self,items,x=53,y=144,w=850,size=19,gap=23):
        for item in items:
            self.rect(x,y+7,5,5,TEAL)
            h=self.text(x+19,y,w-19,item,size)
            y+=h+gap
        return y
    def card(self,x,y,w,h,label,body,color=TEAL,size=17):
        self.rect(x,y,w,h,PAPER);self.rect(x,y,4,h,color)
        self.text(x+17,y+16,w-34,label,19,color=color,bold=True,height=56)
        self.text(x+17,y+61,w-34,body,size,height=h-72)
    def table(self,headers,rows,x=44,y=145,widths=None,size=14,row_height=35):
        widths=widths or [872/len(headers)]*len(headers)
        self.rect(x,y,sum(widths),row_height,INK)
        xx=x
        for value,width in zip(headers,widths):
            self.text(xx+9,y+8,width-18,value,size,color='#FFFFFF',bold=True,height=row_height-8);xx+=width
        y+=row_height
        for i,row in enumerate(rows):
            h=max(row_height,max(len(wrap(v,width-18,size)) for v,width in zip(row,widths))*size*1.35+12)
            self.rect(x,y,sum(widths),h,'#F2F5F9' if i%2==0 else '#FFFFFF')
            xx=x
            for value,width in zip(row,widths):
                self.text(xx+9,y+7,width-18,value,size,height=h-7);xx+=width
            y+=h
        return y


def stats_assets(data):
    episodes=data['episodes'];pairs=[]
    for game in ('game1-1-easy','game2-1-easy','game3-2-easy'):
        group={p:{r['seed']:r for r in episodes if r['game']==game and r['policy']==p} for p in ('SFT','SFT+GAIL-PPO')}
        values=[group['SFT+GAIL-PPO'][seed]['progress_pct']-group['SFT'][seed]['progress_pct'] for seed in (1601,1602,1603,1604)]
        mean=st.mean(values);sd=st.stdev(values);margin=T_CRITICAL_DF3*sd/math.sqrt(4)
        pairs.append(dict(game=game,seed_differences_pp=values,mean=mean,sample_sd=sd,n=4,
                          ci95_low=mean-margin,ci95_high=mean+margin))
    evidence=dict(method='paired t interval, df=3, two-sided 95%; evaluation seed variability only',
                  assumptions='approximate normality of paired differences; n=4, exploratory, not independent retraining uncertainty',results=pairs)
    (OUT/'data/paired_progress_ci.json').write_text(json.dumps(evidence,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(10.8,3.7));fig.patch.set_facecolor('white');ax.set_facecolor('#FAFAFC')
    ax.axvline(0,color='#9AA5B2',lw=1,ls='--')
    for i,r in enumerate(pairs):
        ax.scatter(r['seed_differences_pp'],[i-.10,i-.03,i+.03,i+.10],s=35,color='#4F658A',alpha=.35,zorder=3)
        ax.errorbar(r['mean'],i,xerr=[[r['mean']-r['ci95_low']],[r['ci95_high']-r['mean']]],fmt='o',color='#297F86',capsize=5,elinewidth=2,markersize=7,zorder=4)
    ax.set_yticks(range(3),['1-1 (Train)','2-1 (Train)','3-2 (Test)']);ax.invert_yaxis()
    ax.set_xlabel('Final progress difference: SFT+GAIL-PPO minus SFT (percentage points)')
    for edge in ('top','right','left'):ax.spines[edge].set_visible(False)
    ax.spines['bottom'].set_color('#DFE5EC');ax.grid(axis='x',alpha=.2)
    ax.set_title('Paired seed differences and approximate 95% t intervals',loc='left',pad=18,color=INK)
    fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(OUT/'data'/f'paired_progress_ci.{ext}',dpi=180)
    plt.close(fig)
    return pairs


def make_slides(data,pairs,github):
    agg={(r['policy'],r['game']):r for r in data['aggregates']}
    def mean(p,g,k):return agg[(p,'game'+g+'-easy')][k]['mean']
    def esc(p,g):return str(agg[(p,'game'+g+'-easy')]['escaped'])+'/4'
    slides=[]
    def new(section,title,source=''):
        s=Slide(section,title,source);slides.append(s);return s
    s=new('Reinforcement Learning Project','The Great Escape')
    s.text(52,155,850,'언어 모델에게 방탈출 능력을 가르칠 수 있을까?',30,bold=True)
    s.text(55,230,820,'EscapeBench에서 PPO, SFT, SFT+GAIL-PPO를 비교하다',20,color=MUTED)
    s.text(55,325,820,'20210024 김재현',24,bold=True)
    s.text(55,370,840,'GitHub: '+(github or '주소 확정 후 추가'),15,color=MUTED)
    s.text(55,425,820,'강화학습개론 | 2026.12.08',15,color=MUTED)

    s=new('01 / Question','탐색과 문제 해결을 학습으로 개선할 수 있는가?')
    s.card(45,145,420,270,'탐색과 수집','새 장면을 확인하고 단서를 보존한다.\n필요한 도구를 수집하고 조합한다.\n\n측정: Tools Collected, 진행 곡선',size=18)
    s.card(490,145,420,270,'풀이와 탈출','모은 단서와 도구로 주요 단계를 해결한다.\n최종 탈출 상태에 도달한다.\n\n측정: Key Steps, Progress, 탈출',color='#4F658A',size=18)
    s.text(50,443,860,'동일 원본 모델에서 학습 방식과 Reward를 바꾸고, 같은 평가 조건으로 비교한다.',17)

    s=new('02 / Environment','세 환경 중 두 환경을 학습에 사용했다','EscapeBench fixed commit; results/policy_metrics/validation.json')
    s.table(['환경','역할','Key Steps','Tools'],[['1-1 easy','Train + 평가','24','16'],['2-1 easy','Train + 평가','22','23'],['3-2 easy','Test','28','20']],widths=[250,250,186,186],size=18,row_height=44)
    s.bullets(['EscapeBench의 텍스트 관찰과 결정론적 상태 전이를 사용한다.','Test 3-2는 정책 및 Discriminator 학습에서 제외했다.','3-2는 프로젝트 중 분석한 환경으로, 완전한 미관측 환경은 아니다.'],y=345,size=17,gap=15)

    s=new('03 / Formulation','State는 숨겨져 있고, Agent는 Observation으로 행동한다','src/play_escape_qwen35_9b_batch_scenarios.py; EscapeBench/src/env')
    s.table(['요소','설계'],[
      ['State','장면, 도구, 퍼즐 상태와 해제 조건으로 구성한 환경 내부 상태'],
      ['Observation','현재 장면과 가방, 최근 10턴, 메모, 힌트와 저장된 Plan'],
      ['Action','click / move / apply / input / craft / memo'],
      ['종료','실제 탈출 상태 도달; 시행 상한 2,048행동'],
      ['학습 문제','부분 관측 환경에서 이력을 조건으로 다음 Action을 선택']
    ],widths=[180,692],size=16,row_height=47)
    s.text(52,449,850,'Plan과 Action을 함께 출력한다. memo()와 잘못된 명령 시도도 한 행동으로 센다.',16,color=MUTED)

    s=new('04 / Methods','초기 정책과 학습 신호가 다른 네 방법','reports/data/training_evidence.json')
    s.table(['방법','초기 정책','학습 신호'],[
      ['Baseline','원본 Qwen3.5-9B','추가 학습 없이 추론'],
      ['PPO','원본 Qwen3.5-9B','탈출 + Potential shaping + 행동 비용'],
      ['SFT','원본 Qwen3.5-9B','Expert 및 교정 데이터의 정답 응답'],
      ['SFT+GAIL-PPO','학습 완료한 SFT','Discriminator Reward + 탈출 + 행동 비용']
    ],widths=[215,245,412],size=15,row_height=52)
    s.text(50,425,860,'PPO는 원본에서 학습한 정책이다. SFT+GAIL-PPO는 SFT 이후 PPO를 추가 학습한 정책이다.',17)
    s.text(50,471,860,'기존 보상의 SFT+PPO는 짧은 진단만 수행했으므로 본 비교에 포함하지 않는다.',13,color=MUTED)

    s=new('05 / Imitation Learning','SFT는 523개의 행동 응답을 학습했다','SFT manifest: expert_sft/20261203_171745_ace61750')
    s.card(44,145,423,285,'학습 데이터','Train 두 환경의 Expert 시범 387행동\n교정 데이터 136개\n합계 523개 응답\n\n입력: 당시 관찰과 이력\n정답: Plan + Action + EOS',size=17)
    s.card(489,145,423,285,'학습 설정','Response-only NLL\n입력 Prompt의 loss는 0\n행동별 토큰 평균 loss\n\n1 epoch / learning rate 1e-5\nLoRA rank 8 / optimizer 66회',color='#CA784E',size=17)
    s.text(50,451,860,'소수 시나리오의 시범이다. 시드별 반복 평가와 Test 환경으로 학습 효과를 구분한다.',16)

    s=new('06 / Reward','PPO: 실제 탈출과 주요 단계 진척을 보상한다','src/escape_potential_reward.py')
    s.rect(44,143,872,112,PAPER)
    s.text(65,163,830,'r = 10 × escape + gamma × Phi(next) - Phi(now)',22,bold=True)
    s.text(65,208,830,'    - 0.001 - 0.001 × repeated_no_effect',21)
    s.bullets(['Phi = 5 × 주요 단계 완료 비율; gamma = 0.9998','실제 종료에서는 다음 Phi와 bootstrap value를 0으로 둔다.','시간 상한은 truncation으로 처리하고 value를 bootstrap한다.','도구 수집 자체의 독립 보너스는 없으며, 반복 감점 조건을 별도로 둔다.'],y=285,size=17,gap=16)

    s=new('07 / PPO','256개 환경 행동을 모은 뒤 정책을 업데이트한다','src/escape_multienv_ppo.py: advantages, loss_for_turn; Schulman et al. 2017')
    s.text(50,140,860,'2개 Train 환경 × 4개 시드 × 32행동 = 256행동',22,bold=True,color=TEAL)
    s.text(50,187,860,'총 64회 업데이트, 16,384행동. 업데이트 주기는 생성 토큰 수와 무관하다.',18)
    s.rect(44,236,872,100,PAPER)
    s.text(62,250,835,'Actor loss: mean_t mean_j[ -min(ratio_tj × A_t,',18)
    s.text(62,282,835,'                         clip(ratio_tj, 0.8, 1.2) × A_t) ]',18)
    s.bullets(['환경 행동 단위 GAE로 A_t를 계산하고 해당 응답 토큰에 공유한다.','토큰 손실을 행동 안에서 평균낸 뒤 행동별 동일 가중치로 집계한다.','Critic은 입력 끝의 hidden state로 return을 예측하고 오차를 학습한다.'],y=362,size=16,gap=13)

    s=new('08 / Hyperparameters','같은 PPO 설정에서 초기 정책과 Reward를 비교한다','PPO and GAIL training manifests')
    s.table(['항목','설정','항목','설정'],[
      ['Actor LR','1e-6','Critic LR','1e-4'],
      ['gamma / lambda','0.9998 / 0.95','Clip / Value clip','0.2 / 0.2'],
      ['PPO epoch','1','Minibatch','4행동'],
      ['KL coefficient','0.02','Target KL','0.02'],
      ['LoRA rank','8','Compute dtype','FP32'],
      ['Train seeds','2701~2704','총 수집 / 업데이트','16,384 / 64']
    ],widths=[205,231,205,231],size=15,row_height=40)
    s.text(50,446,855,'원본 가중치와 KL reference는 동결한다. Actor adapter와 Critic을 학습하며, GAIL에서는 Discriminator도 교대로 학습한다.',16)

    s=new('09 / Learned Reward','GAIL: Expert와 정책 행동을 구별하는 점수로 학습한다','docs/GAIL_PPO.md; Ho and Ermon 2016')
    s.text(50,140,855,'공개 관찰과 행동, 행동 결과 → 24개 특징 → Discriminator',20,bold=True)
    s.text(50,185,855,'MLP 24→32→1, 833 parameters. Expert=1, 현재 정책=0으로 학습한다.',17)
    s.rect(44,231,872,91,PAPER)
    s.text(64,252,828,'r = 0.1 × clip(expert_logit, -5, 5) + 10 × escape - 0.001',19,bold=True)
    s.bullets(['Expert A 192행동으로 D 학습, B 195행동으로 D 점검. SFT는 A/B 모두 사용했다.','수집 → Discriminator 갱신 → 같은 수집분 재채점 → PPO 순서다.','Reward는 D와 환경 항이 만든다. Critic은 미래 return을 예측한다.'],y=349,size=16,gap=16)
    s.text(50,476,850,'공개 transition 특징과 log-odds Reward를 사용한 프로젝트의 GAIL 변형이다.',12,color=MUTED)

    s=new('10 / Evaluation','학습을 멈춘 정책을 동일 조건으로 평가했다','results/policy_metrics/validation.json; eval manifests')
    s.table(['항목','공통 조건'],[
      ['모델 / 자원','Qwen3.5-9B, LoRA rank 8 / RTX A6000 단일 GPU'],
      ['평가 규모','3환경 × 4시드 × 4방법 = 48시행; 최대 2,048행동'],
      ['평가 seeds','1601, 1602, 1603, 1604'],
      ['프롬프트 / 기억','매 턴 Plan+Action, memo(), 최근 이력 10턴'],
      ['힌트 / Reasoning','50턴 무진척 시 힌트; 새 힌트 첫 턴 ON'],
      ['생성 설정','temperature 0.7 / ON 4,192토큰, OFF 256토큰']
    ],widths=[205,667],size=15,row_height=42)
    s.text(50,459,850,'평가 중 가중치 업데이트는 0회다. 학습 중 탈출 횟수와 최종 평가를 분리했다.',16)

    s=new('11 / Metrics','탈출뿐 아니라 수집, 진척과 힌트 의존도를 본다','EscapeBench §5.1, §5.3; results/policy_metrics')
    s.table(['Metric','의미'],[
      ['탈출 성공','실제 환경의 최종 탈출 상태에 도달한 시행 수'],
      ['Key Steps / Tools','완료 주요 단계 / 누적 수집 도구 수'],
      ['Progress','(완료 단계 + 수집 도구) / (전체 단계 + 전체 도구)'],
      ['Hints Used / Total Steps','새 힌트 횟수 / 종료까지의 행동 수'],
      ['Early Exit Progress','첫 힌트가 보이기 직전의 Progress'],
      ['진척 간격','직전 진척부터 다음 진척까지 걸린 행동 수']
    ],widths=[255,617],size=15,row_height=42)
    s.text(50,460,850,'Total Steps는 실패의 2,048턴도 포함한다. 힌트 내용이 달라 논문 절대 수치와 직접 비교하지 않는다.',14,color=MUTED)

    s=new('12 / Results','SFT는 2-1에서 성공했지만 Test 탈출은 없었다','results/evaluation_summary.json')
    rows=[[p,esc(p,'1-1'),esc(p,'2-1'),esc(p,'3-2'),str(sum(agg[(p,g)]['escaped'] for g in ('game1-1-easy','game2-1-easy','game3-2-easy')))+'/12'] for p in COLORS]
    s.table(['방법','1-1','2-1','3-2 (Test)','전체'],rows,widths=[292,145,145,145,145],size=18,row_height=48)
    s.bullets(['SFT 이후 GAIL-PPO의 2-1 탈출은 4/4에서 3/4로 감소했다.','일반화를 입증할 Test 탈출 사례는 네 방법 모두 확보하지 못했다.'],y=414,size=17,gap=15)

    s=new('13 / Progress','추가 학습은 최종 Progress를 일관되게 높이지 못했다','results/policy_metrics/summary.json')
    s.image(ROOT/'results/policy_metrics/progress_summary.png',y=126,h=300)
    s.text(50,444,850,'SFT→GAIL-PPO: 1-1 +1.88%p, 2-1 -5.00%p, Test 3-2 -5.21%p.',18,bold=True)
    s.text(50,476,850,'진한 선: 평균 / 옅은 선: 개별 시드 / 음영: ±1 표준편차. 탈출 후 평균은 최종 달성치를 유지한다.',12,color=MUTED)

    s=new('14 / Collection','도구를 더 모았어도 주요 단계는 그대로였다','results/policy_metrics/summary.json')
    s.image(ROOT/'results/policy_metrics/tools_summary.png',y=126,h=300)
    s.text(50,443,855,'1-1의 SFT→GAIL-PPO: 도구 14.75→15.50개, 주요 단계 19.50→19.50개.',17,bold=True)
    s.text(50,474,850,'탐색과 수집의 개선을 이후 퍼즐 해결과 분리해 평가할 필요가 있다.',14,color=MUTED)

    s=new('15 / Before the First Hint','초반 자율 진척은 좋아졌지만 완주로 이어지지 않았다','results/policy_metrics/summary.json; early progress measured before hint')
    s.table(['Early Exit Progress','1-1','2-1','3-2 (Test)'],[[p]+[f"{mean(p,g,'early_exit_progress_pct'):.2f}%" for g in ('1-1','2-1','3-2')] for p in COLORS],widths=[292,193,193,194],size=17,row_height=47)
    s.bullets(['SFT+GAIL-PPO의 첫 힌트 전 Progress는 세 환경 모두 SFT보다 높다.','초반 진척 개선과 최종 성능 하락이 함께 관측됐다.'],y=410,size=17,gap=17)

    s=new('16 / Variability','네 시드만으로 개선과 악화를 확정하기는 어렵다','reports/data/paired_progress_ci.json')
    s.image(OUT/'data/paired_progress_ci.png',x=50,y=128,w=860,h=285)
    s.text(50,432,855,'같은 시드끼리 SFT+GAIL-PPO − SFT의 최종 Progress 차이를 계산했다.',17)
    s.text(50,465,855,'95% paired t CI(df=3), 정규성 가정의 소표본 근사구간이다. 모두 0을 포함하며 반복 학습의 불확실성은 포함하지 않는다.',13,color=MUTED)

    s=new('17 / Reward Audit','성공한 복구 행동에도 음수 Imitation Reward가 있었다','reports/data/reward_audit_summary.json; reward_audit_matched_comparisons.json')
    s.card(44,143,310,292,'학습 중 로그 감사','점검 범위: 9,728행동\n진척 행동: 306개\n음수 Imitation Reward: 52개\n\n판별자의 점수와 실제 진척이 항상 일치하지 않았다.',color='#4F658A',size=17)
    s.table(['2-1 / seed 2703','결과','Imitation Reward'],[
      ['turn 1104: apply','실패','-0.5000'],
      ['turn 1154: craft','조합 성공','+0.0587'],
      ['turn 1174: apply','열쇠 노출 성공','-0.1001']
    ],x=380,y=151,widths=[240,138,150],size=13,row_height=52)
    s.text(393,384,502,'도구를 조합한 뒤 돌아온 유효한 시도도 낮게 평가했다. Expert의 실패 후 복구 문맥과 특징 표현을 보완할 필요가 있다.',16)
    s.text(50,461,855,'이 사례가 최종 성능 하락의 원인임을 단독으로 증명하지는 않는다. 음수 Reward 자체가 음수 Advantage를 뜻하지도 않는다.',12,color=MUTED)

    s=new('18 / Implementation','GPU 없이도 48개 Trajectory를 그대로 재생한다','results/replays/verification.json; scripts/replay_cpu.py')
    s.card(44,144,423,288,'GPU 실행','모델 다운로드 및 검증\nSFT 또는 PPO 학습\n학습 완료 정책의 동결 평가\n\nSlurm 할당과 재개 checkpoint 사용\n서버 경로와 데이터 준비 필요',size=17)
    s.card(489,144,423,288,'CPU 재생','48개 Trajectory / 89,109행동\n관찰, 행동 결과, 진행도와 탈출 대조\n한 턴씩 보기 / 자동 재생 / 구간 보기\n\nPython + PyYAML만 사용\n모델 다운로드와 API 키 불필요',color='#4F658A',size=17)
    s.text(48,455,865,'python scripts/replay_cpu.py --method gail --game game2-1-easy --seed 1604',14,color=TEAL)

    s=new('19 / Conclusion','현재 결과는 보상과 데이터의 보완 방향을 보여준다')
    s.bullets(['SFT는 Train 2-1의 탈출 성능을 높였지만 Test 탈출로 일반화하지 못했다.','PPO와 SFT+GAIL-PPO는 최종 과제 수행을 일관되게 개선하지 못했다.','GAIL-PPO는 초반 진척을 개선했지만, 성공한 복구 행동의 저평가도 확인됐다.','다음 실험은 실패 후 복구 시범을 보완하고 고정 평가 조건에서 효과를 검증한다.'],size=18,y=145,gap=25)
    s.text(50,458,855,'한계: 학습 시나리오 2개, 방법별 학습 1회, 평가 시드 4개. Expert 경로와 소규모 특징 판별자의 적용 범위가 제한적이다.',13,color=MUTED)

    s=new('20 / References','출처와 구현 근거')
    refs=[
      ('EscapeBench: Qian et al.','https://arxiv.org/html/2412.13549v2'),
      ('PPO: Schulman et al. (2017)','https://arxiv.org/abs/1707.06347'),
      ('GAIL: Ho and Ermon (2016)','https://proceedings.neurips.cc/paper/2016/hash/cc7e2b878868cbae992d1fb743995d8f-Abstract.html'),
      ('환경 코드: EscapeBench','https://github.com/qiancheng0/EscapeBench'),
      ('모델: Qwen3.5-9B','https://huggingface.co/Qwen/Qwen3.5-9B')]
    y=139
    for title,url in refs:
        s.text(48,y,864,title,16,bold=True);s.text(48,y+25,864,url,10,color=MUTED);y+=58
    s.text(48,449,864,'실험 설계와 결과 해석: 김재현 / 코드 작성과 로그 분석 보조: Codex',14)
    s.text(48,478,864,'원본 환경과 프로젝트 구현을 구분하며, 사용 코드와 분석 결과는 직접 검토 대상이다.',11,color=MUTED)
    return slides


def render(slides,output):
    prs=Presentation();prs.slide_width=Pt(W);prs.slide_height=Pt(H)
    prs.core_properties.title='The Great Escape'
    prs.core_properties.subject='언어 모델에게 방탈출 능력을 가르칠 수 있을까?'
    prs.core_properties.author='김재현 (20210024)'
    prs.core_properties.keywords='EscapeBench, Reinforcement Learning, PPO, SFT, GAIL'
    pdf=canvas.Canvas(str(output/'The_Great_Escape.pdf'),pagesize=(W,H))
    pdf.setTitle('The Great Escape');pdf.setAuthor('김재현 (20210024)')
    for i,s in enumerate(slides,1):
        slide=prs.slides.add_slide(prs.slide_layouts[6])
        footer=dict(type='text',x=42,y=517,w=870,h=12,lines=[f'The Great Escape  |  20210024 김재현                                        {i:02d} / {len(slides):02d}'],text='',size=9,color=MUTED,bold=False)
        for e in s.elements+[footer]:
            x,y,w,h=[e[k] for k in ('x','y','w','h')]
            if e['type']=='rect':
                shape=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Pt(x),Pt(y),Pt(w),Pt(h))
                shape.fill.solid();shape.fill.fore_color.rgb=RGBColor.from_string(e['color'][1:]);shape.line.fill.background()
                pdf.setFillColor(e['color']);pdf.rect(x,H-y-h,w,h,stroke=0,fill=1)
            elif e['type']=='image':
                path=ROOT/e['path'];slide.shapes.add_picture(str(path),Pt(x),Pt(y),width=Pt(w),height=Pt(h))
                pdf.drawImage(str(path),x,H-y-h,width=w,height=h,mask='auto')
            else:
                size=e['size'];font='NG-Bold' if e['bold'] else 'NG'
                pdf.setFont(font,size);pdf.setFillColor(e['color'])
                # A box per wrapped line avoids dependence on PowerPoint's auto-wrap metrics.
                for j,line in enumerate(e['lines']):
                    yy=y+j*size*1.35
                    tb=slide.shapes.add_textbox(Pt(x),Pt(yy),Pt(w+2),Pt(size*1.35+2));tf=tb.text_frame
                    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.word_wrap=False;tf.vertical_anchor=MSO_ANCHOR.TOP
                    p=tf.paragraphs[0];p.space_before=p.space_after=Pt(0)
                    run=p.add_run();run.text=line;run.font.name='NanumGothic';run.font.size=Pt(size);run.font.bold=e['bold'];run.font.color.rgb=RGBColor.from_string(e['color'][1:])
                    pdf.drawString(x,H-yy-size*.90,line)
        slide.notes_slide.notes_text_frame.text='근거: '+s.source+'\n\n'+'\n'.join(e.get('text','') for e in s.elements if e['type']=='text')
        pdf.showPage()
    pdf.save();prs.save(output/'The_Great_Escape.pptx')
    return prs


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--github-url',default='');args=parser.parse_args()
    OUT.mkdir(exist_ok=True);(OUT/'data').mkdir(exist_ok=True)
    pdfmetrics.registerFont(TTFont('NG',str(OUT/'fonts/NanumGothic-Regular.ttf')))
    pdfmetrics.registerFont(TTFont('NG-Bold',str(OUT/'fonts/NanumGothic-Bold.ttf')))
    data=json.loads((ROOT/'results/policy_metrics/summary.json').read_text())
    assert data['verified_trajectories']==48 and data['verified_actions']==89109
    pairs=stats_assets(data);slides=make_slides(data,pairs,args.github_url)
    prs=render(slides,OUT)
    (OUT/'slide_content.json').write_text(json.dumps([dict(title=s.title,source=s.source,elements=s.elements) for s in slides],ensure_ascii=False,indent=2)+'\n')
    reopened=Presentation(str(OUT/'The_Great_Escape.pptx'));assert len(reopened.slides)==len(slides)
    for i,slide in enumerate(reopened.slides,1):
        for shape in slide.shapes:
            assert shape.left>=0 and shape.top>=0 and shape.left+shape.width<=prs.slide_width+Pt(3) and shape.top+shape.height<=prs.slide_height+Pt(3),(i,shape.name)
    previews=OUT/'previews';previews.mkdir(exist_ok=True)
    doc=fitz.open(OUT/'The_Great_Escape.pdf');assert len(doc)==len(slides)
    thumbs=[]
    for i,page in enumerate(doc,1):
        pix=page.get_pixmap(matrix=fitz.Matrix(1.25,1.25));pix.save(previews/f'slide_{i:02d}.png')
        im=Image.open(previews/f'slide_{i:02d}.png').convert('RGB');im.thumbnail((480,270));thumbs.append(im.copy())
    sheet=Image.new('RGB',(480*4,270*math.ceil(len(thumbs)/4)),'#DEE3EA')
    for i,im in enumerate(thumbs):sheet.paste(im,((i%4)*480,(i//4)*270))
    sheet.save(previews/'contact_sheet.png')
    manifest=dict(title='The Great Escape',author='20210024 김재현',github_url=args.github_url or None,
                  slides=len(slides),data_trajectories=48,data_actions=89109,
                  validation='PPTX re-opened; native shape bounds checked; PDF text rendered with bundled Korean fonts',
                  preview_note='PDF is generated from the same slide specification; previews are PDF renders, not PowerPoint renders',
                  remaining_submission_fields=[] if args.github_url else ['first slide GitHub URL'],
                  source_files={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [Path(__file__),ROOT/'results/policy_metrics/summary.json',ROOT/'results/policy_metrics/metrics.json',OUT/'fonts/NanumGothic-Regular.ttf',OUT/'fonts/NanumGothic-Bold.ttf']},
                  files={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in ('The_Great_Escape.pptx','The_Great_Escape.pdf','slide_content.json')})
    (OUT/'build_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(f'Created {len(slides)} slides: editable PPTX, PDF, previews, source and verification metadata.')


if __name__=='__main__':main()
