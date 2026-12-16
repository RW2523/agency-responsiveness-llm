# Constructed level-0 items: a real comment paired with a real agency reply written to a
# DIFFERENT comment in the same rule. Labels are by construction, confirmed by the coder.
import json
from paths import path
P=json.load(open(path("rules_paras.json"))); R={r['doc']:r for r in json.load(open(path("candidate_rules.json")))}
t={d:{b['n']:b['t'] for b in bl} for d,bl in P.items()}
S=[('2023-22466',[38],[33]),('2023-22466',[35],[48]),('2024-08913',[52],[48]),('2024-08913',[40],[55]),
   ('2022-12296',[20],[28]),('2022-05940',[27],[37]),('2023-16278',[22],[17]),('2025-00324',[72],[82]),
   ('2023-27178',[121],[169]),('2023-27640',[103],[91])]
# trims: (unit -> (comment cut-before marker, response end marker)) to keep clean sentence boundaries
CUT={'Z05':('In response to comments',None),'Z09':('In response to comments',None),
     'Z04':(None,'increase production of critical minerals, battery components, and battery materials.'),
     'Z10':(None,'(64 FR 53080, September 30, 1999).')}
def trim(text,before=None,end=None):
    if before and before in text: text=text[:text.index(before)].strip()
    if end and end in text: text=text[:text.index(end)+len(end)]
    return text
out=[]
for i,(d,cp,rp) in enumerate(S,1):
    r=R[d]
    out.append({'unit_id':f'Z{i:02d}','doc':d,'agency':r['agency'],'title':r['title'],'citation':r['citation'],
                'html_url':r['html_url'],'comment_paras':cp,'response_paras':rp,
                'comment':trim(' '.join(t[d][n] for n in cp),CUT.get(f'Z{i:02d}',(None,None))[0]),
                'response':trim(' '.join(t[d][n] for n in rp),None,CUT.get(f'Z{i:02d}',(None,None))[1]),
                'construction':'reply written to a different comment in the same rule','label_by_design':0})
json.dump(out,open(path("swapped_pairs.json"),'w'),indent=1)
for o in out: print(o['unit_id'],len(o['comment'].split()),len(o['response'].split()))
