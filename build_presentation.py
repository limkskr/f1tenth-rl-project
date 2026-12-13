"""Build the presentation and CSVs from the recorded evaluation runs."""
from pathlib import Path
import json,csv,os
from statistics import mean
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager
from pptx import Presentation
from pptx.util import Inches
os.chdir(Path(__file__).resolve().parent)
P=Path
out=P('presentation')
out.mkdir(exist_ok=True)
def read(f):return json.loads(P(f).read_text(encoding='utf8'))
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
models=['0','50','100']
names=['지도 제어기','50% PPO','100% PPO']
tracks=['Spa','Sochi','Silverstone','Budapest']
colors=['#556989','#007E72','#CA531C']
ink='#102B43'; muted='#48627A'; line='#DCE5EB'
r1=P('runs/dry_interim_retest_20261213')
hist=P('runs/dry_png_road_geometry_20261213')
sel=[read(r1/'selection.json'),read('phase_2_selection.json')]
records=[]; pairs=[]; summary=[]; learning=[]
for phase in [1,2]:
    for m in models:
        a=read(r1/f'phase_1_final/basic/{m}/episodes.json') if phase==1 else [e for f in P(f'ppo{m}/phase_2/final').rglob('episodes.json') for e in read(f)]
        a.sort(key=lambda e:(tracks.index(e['track']),e['case']))
        if m=='0':base=a
        assert len(a)==(40 if phase==1 else 20)
        for e,b in zip(a,base):
            assert all(e[k]==b[k] for k in ['track','case','start_index','seed','initial_speed_mps','yaw_rad'])
            assert e['result']==b['result']=='finish'
            n=e['requested_laps']
            row=dict(phase=phase,ppo=m,track=e['track'],slot=e['case'],start_index=e['start_index'],seed=e['seed'],yaw=e['yaw_rad'],speed=e['initial_speed_mps'],laps=n,result=e['result'],seconds=e['seconds'],lap_s=e['seconds']/n,stops=len(e['pit_stops']))
            for key in ('straight','bend','hairpin'):
                row[key+'_s']=e['sector_times_s'][key]/n
                row[key+'_mps']=e['sector_progress_m'][key]/e['sector_times_s'][key]
            records.append(row)
            if m!='0':pairs.append(dict(phase=phase,ppo=m,track=e['track'],slot=e['case'],map_minus_ppo_s=(b['seconds']-e['seconds'])/n))
        for t in ['All']+tracks:
            g=[r for r in records if r['phase']==phase and r['ppo']==m and (r['track']==t or t=='All')]
            summary.append(dict(phase=phase,ppo=m,track=t,finishes=len(g),mean_lap_s=mean(e['lap_s'] for e in g),stops=sum(e['stops'] for e in g)))
h=read(hist/'completion_progress.json')
for phase in [1,2]:
    for b in range(1,sel[phase-1]['snapshot_block' if phase==1 else 'final_after']+1):
        for m in models:
            if phase==1:
                v=read(hist/'phase_1_baseline/metrics.json')['overall'] if m=='0' else h[b-1]['models'][m]['validation']
                step=h[b-1]['models']['50']['step']
                time=v['mean_lap_s']
            else:
                v=read(f'phase_2_validation_block_{b:02}.json')[m]
                step=read(f'ppo50/phase_2/checkpoint_{b:02}.json')['steps']
                time=v['mean_lap_s_per_finished_race']
            learning.append(dict(phase=phase,ppo=m,block=b,steps=step,finishes=v['finishes'],cases=v['cases'],lap_s=time,chosen=sel[phase-1]['checkpoint_blocks'].get(m)==b))
for f,r in [('races',records),('paired',pairs),('summary',summary),('learning',learning)]:save(f+'.csv',r)
def avg(phase,m,t='All'):return next(e['mean_lap_s'] for e in summary if (e['phase'],e['ppo'],e['track'])==(phase,m,t))
fonts={f.name for f in font_manager.fontManager.ttflist}
font=next(f for f in ['Malgun Gothic','AppleGothic','Noto Sans CJK KR','NanumGothic'] if f in fonts)
mpl.rcParams.update({'font.family':font,'font.size':14,'pdf.fonttype':42,'text.color':ink,'axes.unicode_minus':False,'axes.labelcolor':muted})
pdf=PdfPages(out/'F1TENTH.pdf')
ppt=Presentation();ppt.slide_width=Inches(13.33333);ppt.slide_height=Inches(7.5)
files=[]
def txt(x,y,s,size=15,c=ink,b=False,side='left'):
    fig.text(x,y,s,fontsize=size,color=c,weight='bold' if b else 'normal',ha=side,va='center')
def page(tag,title,note):
    global fig
    fig=plt.figure(figsize=(16,9),facecolor='white')
    txt(.055,.935,'F1TENTH    /    '+tag,14,colors[1],True)
    txt(.946,.935,f'{len(files)+1:02}     RL    /    PPO',12,muted,False,'right')
    txt(.055,.836,title,30,ink,True)
    txt(.055,.063,note,13,muted)
    fig.add_artist(plt.Line2D([.055,.945],[.112,.112],color=line,transform=fig.transFigure))
def finish(name):
    path=out/(f'{len(files)+1:02}_'+name+'.png');files.append(path)
    fig.savefig(path,dpi=135);pdf.savefig(fig)
    slide=ppt.slides.add_slide(ppt.slide_layouts[6])
    slide.shapes.add_picture(str(path),0,0,width=ppt.slide_width,height=ppt.slide_height)
    plt.close(fig)
def axis(pos):
    ax=fig.add_axes(pos);ax.set_axisbelow(True);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=8,colors=muted)
    return ax
def legend():
    for i,x in enumerate([.17,.42,.67]):txt(x,.742,'●  '+names[i],15,colors[i],True)
def paragraph(y,label,detail):
    txt(.065,y,label,20,colors[1],True)
    txt(.065,y-.066,detail,16)
page('연구 질문','지도 제어기에 PPO를 섞으면 어디서 빨라질까?','사전 맵을 제공한 시뮬레이션  |  기존 평가 트랙 재사용  |  2차는 출발 조건을 조정한 비교')
for ph,y,title in [(1,.66,'1차    정상 접지 · 1랩'),(2,.399,'2차    타이어 마모 · 20랩')]:
    a,b=avg(ph,'0'),avg(ph,'50')
    txt(.06,y,title,20,ink,True)
    txt(.06,y-.089,f'지도 제어기  {a:.2f}초    →    50% PPO  {b:.2f}초',21)
    txt(.92,y-.043,f'{100*(a-b)/a:.2f}% 단축',32,colors[1],True,'right')
txt(.06,.175,'두 조건 모두 혼합 제어가 가장 빨랐다. 100% PPO는 직선 가속에서 큰 차이를 보였다.',17,muted)
finish('overview')
page('실험 설계','같은 출발 조건에서 제어 방식 세 가지를 비교했다','학습 12개 · 검증 4개 · 평가 4개 · 예비 3개   |   속도 상한 20 m/s   |   주행 명령 간격 0.08초')
paragraph(.68,'0%   지도 제어기','중심선과 곡률로 조향 및 목표 속도를 계산한다. 마모 조건에서는 접지력과 교체 규칙을 반영한다.')
paragraph(.49,'50%   혼합 제어','지도 제어기와 PPO의 조향 및 목표 속도를 매 스텝 평균한다. 혼합 환경에서 학습하며 피트 판단도 함께 반영한다.')
paragraph(.30,'100%   PPO 직접 제어','지도 영상과 도로 형상, LiDAR, 차량 상태를 관측해 조향과 속도를 출력한다. 2차는 내구도와 피트 상태도 관측한다.')
finish('design')
for ph in [1,2]:
    n=40 if ph==1 else 8
    page(f'{ph}차    /    학습 및 검증', '1차는 B77과 B34를 주행 모델로 선정했다' if ph==1 else '2차는 완주율을 우선해 B1과 B7을 선정했다',
         'B80 선정 시점까지 표시 · 이후 B81~95는 선정 후 기록   |   완주한 경기만 랩타임에 포함 · 완주 0건은 빈칸' if ph==1 else '검증 트랙 4개 × 2경기   |   100% PPO의 B10은 60.20초였지만 7/8 완주   |   원은 채택 체크포인트')
    legend()
    for k,pos in enumerate([[.126,.495,.79,.18],[.126,.218,.79,.19]]):
        ax=axis(pos);ax.grid(axis='y',color=line)
        for i,m in enumerate(models):
            a=[v for v in learning if v['phase']==ph and v['ppo']==m]
            x=np.array([e['steps'] for e in a])/1000
            y=np.array([100*e['finishes']/n if not k else e['lap_s'] or np.nan for e in a])
            ax.plot(x,y,color=colors[i],ls=[':', '-', '--'][i],lw=2.5,marker=['','o','s'][i],ms=4 if ph==1 else 6)
            if k and i:
                ix=next(j for j,e in enumerate(a) if e['chosen'])
                ax.scatter(x[ix],y[ix],s=150,facecolor='white',edgecolor=colors[i],lw=2.7,zorder=5)
                ax.annotate(f"B{a[ix]['block']}  {y[ix]:.2f}초",(x[ix],y[ix]),xytext=((-8 if ph==1 else 10),13 if i==1 else -23),textcoords='offset points',ha='right' if ph==1 else 'left',color=colors[i],weight='bold',bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1))
        ax.set_ylabel('완주율 (%)' if not k else '랩타임 (초)')
        if not k:
            ax.set_ylim((-6,107) if ph==1 else (84,104));ax.set_yticks([0,50,100] if ph==1 else [87.5,100]);ax.tick_params(labelbottom=False)
        else:ax.set_xlabel('모델별 누적 학습 스텝 (천 단위)')
    finish(f'phase{ph}_learning')
    page(f'{ph}차    /    트랙별 평가','정상 접지에서 50% PPO가 40건 중 31건을 더 빨리 완주했다' if ph==1 else '마모 환경에서 50% PPO가 20건 중 16건을 더 빨리 완주했다',
        '각 모델 40/40 완주   |   트랙당 10회 정지 출발   |   단위는 초/랩' if ph==1 else '각 모델 20/20 완주   |   트랙당 5회 × 20랩   |   피트 시간을 포함한 초/랩')
    legend()
    ax=axis([.165,.19,.54,.493]);ax.grid(axis='x',color=line)
    for i,m in enumerate(models):
        y=np.arange(4)+(i-1)*.235;vals=[avg(ph,m,t) for t in tracks]
        ax.barh(y,vals,.19,color=colors[i])
        for v,z in zip(vals,y):ax.text(v+1,z,f'{v:.2f}',va='center',fontsize=12)
    ax.set_xlim(0,108);ax.set_yticks(np.arange(4),tracks);ax.set_ylim(3.48,-.5)
    for i,m in enumerate(models):
        txt(.756,.63-i*.175,names[i],15,colors[i],True)
        txt(.756,.565-i*.175,f'{avg(ph,m):.2f}초',25,ink,True)
    finish(f'phase{ph}_test')
page('효용 분석    /    구간별 시간','50% PPO는 직선에서 잃은 시간보다 코너에서 더 많이 줄였다','지도 제어기 시간 - 혼합 제어 시간   |   구간은 중심선 곡률 기준   |   별도 타이어 교체 정차 시간은 구간 합계에서 제외')
ax=axis([.17,.23,.51,.47]);ax.grid(axis='x',color=line);ax.axvline(0,color=ink)
for j,ph in enumerate([1,2]):
    y=np.arange(3)+j*.32
    for z,key in zip(y,['straight_s','bend_s','hairpin_s']):
        a,b=[mean(e[key] for e in records if e['phase']==ph and e['ppo']==m) for m in ['0','50']]
        v=a-b
        ax.barh(z,v,.26,color=[colors[0],colors[1]][j])
        ax.text(v+(.05 if v>0 else -.05),z,f'{v:+.2f}',va='center',ha='left' if v>0 else 'right')
ax.set_yticks(np.arange(3)+.16,['직선','일반 커브','급커브']);ax.invert_yaxis();ax.set_xlim(-2.05,2.5);ax.set_xlabel('랩당 단축 시간 (초)')
txt(.22,.745,'●  1차 정상 접지',15,colors[0],True);txt(.43,.745,'●  2차 마모',15,colors[1],True)
txt(.724,.61,'2차 코너 합계',17);txt(.724,.52,'약 2.96초 단축',23,colors[1],True)
txt(.724,.38,'2차 직선',17);txt(.724,.29,'약 1.35초 손실',23,colors[2],True)
finish('sector_gain')
page('효용 분석    /    동일 출발 비교','효과가 가장 큰 트랙은 Sochi였다','점 하나는 같은 출발 조건의 지도 제어기와 50% PPO 시간 차이   |   세로선 오른쪽이면 50% PPO가 빠름')
for i,ph in enumerate([1,2]):
    ax=axis([.143+i*.46,.225,.338,.435])
    ax.grid(axis='x',color=line);ax.axvline(0,color=ink,lw=1.5)
    for k,t in enumerate(tracks):
        vals=[e['map_minus_ppo_s'] for e in pairs if e['phase']==ph and e['track']==t and e['ppo']=='50']
        ax.scatter(vals,k+np.linspace(-.23,.23,len(vals)),s=49,c=[colors[1] if v>0 else colors[2] for v in vals])
    ax.set_ylim(3.5,-.5);ax.set_xlim(-1.6,4.6);ax.set_yticks(range(4),tracks);ax.set_xlabel('랩당 단축 시간 (초)')
    txt(.143+i*.46,.712,['1차   31 / 40','2차   16 / 20'][i],18,colors[1],True)
finish('paired')
page('2차    /    타이어 전략','50% PPO는 5회 더 교체하고도 경기당 31.92초 빨랐다','20경기 합계   |   마모율 0.006 · 내구도 50% 이하 접지력 급감 · 교체 정차 2초   |   교체 시점만의 효과는 분리되지 않음')
legend()
ax=axis([.09,.216,.54,.467]);ax.grid(axis='y',color=line)
for i,m in enumerate(models):
    vals=[next(e['stops'] for e in summary if e['phase']==2 and e['ppo']==m and e['track']==t) for t in tracks]
    bars=ax.bar(np.arange(4)+(i-1)*.243,vals,.22,color=colors[i]);ax.bar_label(bars,padding=4)
ax.set_xticks(range(4),tracks);ax.set_ylabel('교체 횟수');ax.set_ylim(0,13);ax.set_yticks([0,5,10])
for i,m in enumerate(models):
    txt(.70,.59-i*.15,names[i],16,colors[i],True)
    txt(.89,.59-i*.15,str(sum(e['stops'] for e in records if e['phase']==2 and e['ppo']==m))+'회',22,ink,True,'right')
finish('pit_stops')
page('효용의 한계    /    100% PPO','100% PPO도 급커브에서는 빨랐지만 직선에서 뒤처졌다','2차 평가 20경기   |   구간 진행 거리 합계 ÷ 구간 시간 합계   |   순간 최고속도와 구분')
legend()
ax=axis([.098,.22,.56,.45]);ax.grid(axis='y',color=line)
for i,m in enumerate(models):
    g=[e for e in records if e['phase']==2 and e['ppo']==m]
    vals=[sum(e[k+'_mps']*e[k+'_s'] for e in g)/sum(e[k+'_s'] for e in g) for k in ['straight','bend','hairpin']]
    bars=ax.bar(np.arange(3)+(i-1)*.253,vals,.235,color=colors[i]);ax.bar_label(bars,fmt='%.2f',padding=5)
ax.set_xticks(range(3),['직선','일반 커브','급커브']);ax.set_ylabel('평균 진행 속도 (m/s)');ax.set_ylim(0,12)
txt(.70,.56,'100% PPO의 직선 손실',16,ink,True)
txt(.70,.47,'약 15.23초 / 랩',23,colors[2],True)
txt(.70,.36,'지도 제어기와 비교한 값',14,muted)
finish('sector_speed')
page('결론    /    해석 범위','이번 비교에서 가장 유용한 방식은 혼합 제어였다','다음 검증   |   미사용 트랙과 복수 학습 시드에서 같은 절차로 평가하고 피트 판단만 바꾼 대조군을 추가')
paragraph(.68,'관측한 효과','50% PPO는 완주율을 유지하면서 평균 랩타임을 1차 2.72%, 2차 2.85% 줄였다. 두 실험 모두 코너에서 이득이 컸다.')
paragraph(.49,'해석의 한계','Spa에서는 두 실험 모두 지도 제어기가 더 빨랐다. 100% PPO의 결과까지 고려하면 PPO 비중과 성능은 비례하지 않았다.')
paragraph(.30,'평가 범위','평가 트랙을 재사용했다. 2차는 Spa 충돌을 확인한 뒤 모든 트랙의 첫 출발 지점을 0%에서 10%로 바꾼 후속 비교다.')
finish('conclusion')
pdf.close()
ppt.save(out/'F1TENTH.pptx')
html='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>F1TENTH | 1·2차 실험</title><style>body{margin:0;background:#e5edf3;font:16px sans-serif;color:#102b43}nav{position:sticky;top:0;background:#102b43;color:white;padding:14px;text-align:center}a{color:white;margin:0 10px}img{width:100%;display:block;margin:16px auto;max-width:1280px}footer{text-align:center;margin:25px}</style><nav>F1TENTH　<a href="F1TENTH.pptx">PPTX</a><a href="F1TENTH.pdf">PDF</a><a href="summary.csv">결과표</a><a href="races.csv">경기별 데이터</a></nav>'''
(out/'index.html').write_text(html+''.join(f'<img src="{p.name}" alt="{p.stem}">' for p in files)+'</html>',encoding='utf8')
