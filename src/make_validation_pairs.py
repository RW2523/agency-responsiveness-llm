import json,random,re
from paths import path
P=json.load(open(path("rules_paras.json"))); R={r['doc']:r for r in json.load(open(path("candidate_rules.json")))}
txt={d:{b['n']:b['t'] for b in bl} for d,bl in P.items()}
def cut(t,a=None,b=None):
    i=t.index(a) if a else 0
    j=(t.index(b,i)+len(b)) if b else len(t)
    return t[i:j]
def build(d,paras,slices=None):
    if slices:
        return ' '.join(cut(txt[d][n],a,b) for n,a,b in slices)
    return ' '.join(txt[d][n] for n in paras)
S=[ # doc, comment paras, comment slices, response paras, response slices, sampling note
('2025-18827',[15],[(15,'One comment advocated','decide to stop participating.')],[15],[(15,'VA takes note',None)],'response may address a different point'),
('2026-19694',[107],None,[109,110,111],None,'response may address a different point'),
('2024-03456',[293],[(293,'A commenter believes',None)],[294],None,'short response'),
('2024-03456',[233],None,[234],None,'declines without stated reasons'),
('2024-03456',[151],None,[152],None,'declines without stated reasons'),
('2026-11531',[26],[(26,'One commenter expressed general opposition','proposal at hand.')],[26],[(26,'HHS acknowledges concerns','as proposed.')],'acknowledges without reasons'),
('2024-02023',[30],None,[31],None,'opposition without basis'),
('2023-03952',[67],None,[68],None,'deferral to future guidance'),
('2023-03952',[70],None,[71],None,'out-of-scope reply'),
('2024-08913',[89],None,[90],None,'deferral'),
('2024-08913',[98],None,[99],None,'out-of-scope reply'),
('2022-18060',[285],None,[286],None,'procedural deferral'),
('2025-18827',[14],[(14,'These comments raised concerns','negatively impacted the legacy cohort.')],[14],[(14,'Many of the comments','outside the scope of this rulemaking.'),(14,'As these comments were outside',None)],'out-of-scope reply'),
('2023-27178',[113],None,[114],None,'response may address a different point'),
('2023-16278',[33],None,[34],None,'short response'),
('2023-22466',[29],None,[30],None,'reasoned response'),
('2023-22466',[20],None,[21],None,'reasoned response'),
('2022-18060',[282],None,[283],None,'reasoned response'),
('2022-05940',[41],None,[42,43],None,'reasoned response'),
('2022-12296',[52],None,[53,54],None,'reasoned response'),
('2023-27640',[54],None,[55],None,'reasoned response'),
('2023-16278',[13],None,[14],None,'reasoned response'),
('2024-08913',[92],None,[93],None,'reasoned response'),
('2026-04135',[24],None,[33],None,'reasoned response'),
('2026-19694',[87],None,[93,94],None,'reasoned response'),
('2026-03995',[71],None,[72,73],None,'reasoned response'),
('2025-19689',[166],[(166,'One commenter argued','impose a cost on consumers.')],[166,167],[(166,'It is possible',None),(167,None,None)],'reasoned response'),
('2025-00324',[60],None,[61],None,'reasoned response'),
('2022-24111',[53],None,[54],None,'reasoned response'),
('2022-24111',[55],None,[56],None,'commitment to future action'),
]
out=[]
for d,cp,cs,rp,rs,note in S:
    r=R[d]
    out.append({'doc':d,'agency':r['agency'],'title':r['title'],'citation':r['citation'],'html_url':r['html_url'],
      'comment_paras':cp,'response_paras':rp,'comment':build(d,cp,cs),'response':build(d,rp,rs),'sampling_note':note})
random.seed(790); random.shuffle(out)
for i,o in enumerate(out,1): o['unit_id']=f"V{i:02d}"
json.dump(out,open(path("validation_pairs.json"),'w'),indent=1)
from collections import Counter
print(len(out), len({o['agency'] for o in out}),'agencies', len({o['doc'] for o in out}),'rules')
print(Counter(o['sampling_note'] for o in out))
for o in out: print(o['unit_id'],o['doc'],len(o['comment'].split()),len(o['response'].split()))
