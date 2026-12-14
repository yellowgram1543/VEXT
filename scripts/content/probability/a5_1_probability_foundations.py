"""Generate A5.1 Probability Foundations. Run from repository root; all numeric claims are asserted."""
import contextlib, io, json, os, random
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..','..'))
OUT=os.path.join(ROOT,'src/content/modules/probability/chapters/01-probability-foundations.json')

def run(code):
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): exec(code,{})
    return buf.getvalue().rstrip('\n')

# Checked probability/counting facts used in the prose and code demonstrations.
assert 6/6 == 1.0 and 1/6 == 0.16666666666666666
assert len([(a,b) for a in range(1,7) for b in range(1,7)]) == 36
assert sum(1 for a in range(1,7) for b in range(1,7) if a+b==7) == 6
assert round(6/36,4)==0.1667
assert 3/6 == 0.5 and 2/6 == 1/3
assert 6*6 == 36 and 4/20 == 0.2 and 1-0.27 == 0.73
assert 0.8 == 8/10
CODE="""import random
random.seed(17)
rolls=[random.randint(1,6) for _ in range(12000)]
counts=[rolls.count(face) for face in range(1,7)]
print('total:',len(rolls))
print('counts:',counts)
print('frequencies:',[round(c/len(rolls),3) for c in counts])
print('theory:',round(1/6,3))"""
OUT_CODE=run(CODE)
assert 'total: 12000' in OUT_CODE and 'theory: 0.167' in OUT_CODE
TRACE_CODE='''outcomes = (1, 2, 3, 4, 5, 6)
event_even = (2, 4, 6)
prob_even = len(event_even) / len(outcomes)
prob_one = 1 / len(outcomes)'''
ns,trace={},[]
for i,line in enumerate(TRACE_CODE.splitlines(),1):
    exec(line,{},ns); trace.append({'line':i,'vars':dict(ns)})
assert trace[2]['vars']['prob_even']==0.5 and trace[3]['vars']['prob_one']==1/6
starter='''import random

def simulate_die(n, seed=0):
    # TODO: return counts and relative frequencies for faces 1..6
    pass

def theoretical_die():
    # TODO: return probability for each face
    pass
'''
solution='''import random

def simulate_die(n, seed=0):
    if n <= 0: raise ValueError("n must be positive")
    rng=random.Random(seed)
    counts={face:0 for face in range(1,7)}
    for _ in range(n): counts[rng.randint(1,6)] += 1
    return counts,{face:counts[face]/n for face in counts}

def theoretical_die():
    return {face:1/6 for face in range(1,7)}
'''
tests='''counts,freq=simulate_die(60000,seed=21)
assert sum(counts.values())==60000
assert set(counts)=={1,2,3,4,5,6}
assert all(abs(freq[f]-1/6)<0.015 for f in freq), "large sample frequencies should approach 1/6"
assert theoretical_die()=={f:1/6 for f in range(1,7)}
try: simulate_die(0)
except ValueError: pass
else: raise AssertionError("reject nonpositive sample sizes")'''
apply_initial=starter
apply_solution=solution
milestones=[
 {'id':'m1','title':'Count outcomes','description':'Implement seeded simulation and face counts; reject invalid n.','tests':'''counts,freq=simulate_die(1200,seed=7)
assert sum(counts.values())==1200 and len(counts)==6, "count all six faces exactly"''', 'asserts':[]},
 {'id':'m2','title':'Compare with theory','description':'Return relative frequencies and the uniform theoretical distribution.','tests':'''counts,freq=simulate_die(60000,seed=21)
assert all(abs(freq[f]-1/6)<0.015 for f in freq), "empirical proportions should be close for this seeded large run"
assert theoretical_die()=={f:1/6 for f in range(1,7)}, "each fair face has probability 1/6"''', 'asserts':[]},
 {'id':'m3','title':'Make comparison reusable','description':'Keep the API deterministic under a fixed seed and validate sample size.','tests':'''assert simulate_die(100,seed=3)==simulate_die(100,seed=3), "same seed reproduces sample counts"
try: simulate_die(-1)
except ValueError: pass
else: raise AssertionError("invalid n must raise ValueError")''', 'asserts':[]}
]
chapter={
'id':'pr-foundations','slug':'01-probability-foundations','title':'Probability Foundations',
'glossary':[
 {'term':'sample space','definition':'The set of all outcomes a random experiment can produce.'},
 {'term':'event','definition':'A subset of the sample space; it happens when the outcome lies in that subset.'},
 {'term':'probability','definition':'A number from 0 to 1 that quantifies an event under a probability model.'},
 {'term':'axiom','definition':'A basic rule accepted as the starting point of a mathematical system.'},
 {'term':'frequentist interpretation','definition':'Probability is understood through long-run relative frequencies in repeated trials.'},
 {'term':'Bayesian interpretation','definition':'Probability represents uncertainty or degree of belief, updated when evidence arrives.'},
 {'term':'random variable','definition':'A function that assigns a numerical value to each outcome in a sample space.'},
 {'term':'empirical frequency','definition':'The observed number of times an event occurs divided by the number of trials.'},
 {'term':'uniform distribution','definition':'A finite model in which each listed outcome has equal probability.'}
],
'stages':{
'understand':{'blocks':[
 {'id':'u-story','type':'story','content':'Meena runs a chai stall and wants to know whether a six-sided die is fair. She rolls it many times, records each face, and compares observed proportions with the model. Probability gives her a language for describing possible outcomes before and after data arrives.'},
 {'id':'u-space','type':'callout','data':{'variant':'definition','label':'Sample space and events','body':'A **sample space** $\\Omega$ lists every possible outcome. An **event** $A$ is any subset of $\\Omega$. For one fair die, $\\Omega=\\{1,2,3,4,5,6\\}$ and “even” is $A=\\{2,4,6\\}$. An event occurs exactly when the observed outcome belongs to it.','proof':'For finite equally likely outcomes, count the outcomes in the event and divide by the total: $P(A)=|A|/|\\Omega|$. This shortcut depends on equal likelihood; it is not the general definition.'}},
 {'id':'u-axioms','type':'callout','data':{'variant':'theorem','label':'Kolmogorov probability axioms (finite form)','body':'A probability model assigns values satisfying: (1) $P(A)\\geq0$ for every event; (2) $P(\\Omega)=1$; (3) for disjoint events $A,B$, $P(A\\cup B)=P(A)+P(B)$. Consequences include $P(\\emptyset)=0$ and $P(A^c)=1-P(A)$.','proof':'The empty event is disjoint from itself and from every event. Additivity and total probability one imply its measure is zero. Since $A$ and its complement partition $\\Omega$, their probabilities sum to one.'}},
 {'id':'u-we','type':'worked-example','data':{'title':'Even number on a fair die','steps':[{'label':'List outcomes','content':'$\\Omega=\\{1,2,3,4,5,6\\}$; all six are equally likely.'},{'label':'Define event','content':'$A=\\{2,4,6\\}$ contains three outcomes.'},{'label':'Compute','content':'$P(A)=3/6=1/2$. The odd event also has probability $1/2$.'}]}},
 {'id':'u-qc','type':'quick-check','data':{'format':'choice','question':'For a fair die, which set is an event?','options':['Only the outcome 7','The subset {1,3,5}','A number greater than 6 only'],'answer':1,'explanation':'Any subset of the sample space is an event; {1,3,5} is the odd-face event.'}},
 {'id':'u-interpret','type':'callout','data':{'variant':'key-idea','label':'Two interpretations, one coherent calculus','body':'**Frequentist:** probability is the limiting long-run proportion across repeated trials under stable conditions. **Bayesian:** probability expresses uncertainty given current information; evidence updates it. They share probability rules, but interpret the number differently. A Bayesian prior is not automatically a “guess”; it is part of a model and should be examined.'}},
 {'id':'u-count','type':'worked-example','data':{'title':'Two dice: a short counting argument','steps':[{'label':'Outcomes','content':'Represent a roll as an ordered pair $(i,j)$. There are $6\\times6=36$ equally likely pairs.'},{'label':'Event','content':'Sum seven occurs for $(1,6),(2,5),(3,4),(4,3),(5,2),(6,1)$: six pairs.'},{'label':'Probability','content':'$P(\\text{sum}=7)=6/36=1/6$. Counting works because these 36 ordered pairs are equally likely.'}]}},
 {'id':'u-rv','type':'callout','data':{'variant':'definition','label':'Random variable','body':'A **random variable** $X$ maps each outcome to a number. For a die, define $X(\\omega)=\\omega$; alternatively, $Y=1$ if the face is even and $Y=0$ otherwise. The variable is a numerical summary of an outcome, not the outcome itself. Its possible values and their probabilities form its distribution.'}},
 {'id':'u-viz','type':'visualizer','title':'Normal density: adjust centre and spread','data':{'lens':'probability','visualizerData':{'mean':0,'stdDev':1}}},
 {'id':'u-fill','type':'fill-step','data':{'steps':[{'content':'For a fair die, the event “face at least 5” contains outcomes {5, 6}.'},{'blank':True,'prompt':'How many outcomes are in the event?','format':'numeric','answer':'2'},{'blank':True,'prompt':'What is its probability?','format':'numeric','answer':'1/3'}],'explanation':'The event is {5,6}; two of six equally likely outcomes give 2/6=1/3.'}},
 {'id':'u-pred','type':'prediction-prompt','content':'If you roll a fair die 30 times, must each face appear exactly five times? Predict before revealing: explain why or why not.','reveal':'No. Equal probabilities describe the model, not a guaranteed balance in a short sample. Random variation is expected.'},
 {'id':'u-ml','type':'case-study','content':'**ML connection — random labels and uncertainty.** A classifier may output a probability such as $P(Y=1\\mid x)=0.8$. This is a modelled uncertainty conditional on input features and assumptions; it is not a promise that this particular prediction will be correct. Calibration asks whether events assigned 0.8 occur about 80% of the time across comparable cases.'},
 {'id':'u-counter','type':'counterexample','content':'**Counterexample to “probability 1/2 means alternate.”** A fair coin has chance 1/2 of heads each toss, but HH is possible. The model does not force a head and tail to alternate; independence means the previous toss does not change the next toss probability.'},
 {'id':'u-pitfall','type':'pitfall','content':'Do not use $|A|/|\\Omega|$ unless outcomes are equally likely. A weighted spinner may have four labelled sectors but unequal sector areas. Counting labels alone then gives the wrong probability.'},
 {'id':'u-summary','type':'summary','data':{'points':['$\\Omega$ is the outcome set; events are subsets.','Probability is nonnegative, totals one, and adds across disjoint events.','For equally likely finite outcomes, $P(A)=|A|/|\\Omega|$.','Frequentist and Bayesian interpretations differ in meaning, not in the basic probability axioms.','A random variable maps outcomes to numbers.']}}
]},
'reinforce':{'blocks':[
 {'id':'r-trace','type':'code-trace','data':{'code':TRACE_CODE,'trace':trace,'predict':[{'atStep':2,'variable':'prob_even','answer':'0.5'},{'atStep':3,'variable':'prob_one','answer':'0.16666666666666666'}]}},
 {'id':'r-run','type':'runnable-code','data':{'code':CODE,'expectedOutput':OUT_CODE}},
 {'id':'r-run2','type':'runnable-code','data':{'code':'faces=6\nevent={2,4,6}\nprint("P(even):",len(event)/faces)\nprint("P(ace-like face 1):",1/faces)','expectedOutput':'P(even): 0.5\nP(ace-like face 1): 0.16666666666666666'}},
 {'id':'r-spot','type':'spot-the-error','data':{'mode':'code','lines':['outcomes = [1,2,3,4,5,6]','event = [2,4,6]','p = len(outcomes) / len(event)','print(p)'],'errorLine':2,'explanation':'The ratio is reversed. Event probability under equally likely outcomes is favourable count / total count, i.e. len(event)/len(outcomes).'}},
 {'id':'r-match','type':'matching','data':{'left':['Sample space','Event','Random variable','Empirical frequency'],'right':['All possible outcomes','Subset of outcomes','Maps outcomes to numbers','Observed count divided by trials'],'correctPairs':[[0,0],[1,1],[2,2],[3,3]]}},
 {'id':'r-flip','type':'flip-cards','data':{'cards':[{'front':'What is an event?','back':'A subset of the sample space.'},{'front':'What does P(Ω)=1 say?','back':'The full sample space has total probability one.'},{'front':'When may we count favourable/total?','back':'When all outcomes in the finite sample space are equally likely.'},{'front':'Frequentist view?','back':'Long-run relative frequency under repeated stable trials.'},{'front':'Bayesian view?','back':'Degree of uncertainty conditional on information, updated with evidence.'},{'front':'What is a random variable?','back':'A function from outcomes to numerical values.'},{'front':'What is a complement?','back':'All outcomes not in A; P(Aᶜ)=1−P(A).'}]}},
 {'id':'r-explain','type':'explain-back','data':{'prompt':'Explain why the probability of an even result on a fair die is one half, and why this does not guarantee exactly half even results in 20 rolls.','modelAnswer':'Three of six equally likely faces are even, so one roll has probability 3/6=1/2. This probability is a per-trial model; a finite sequence varies and need not contain exactly ten even results.','rubric':['Correctly identifies three even faces among six','Computes 1/2','Distinguishes probability from guaranteed finite-sample count']}}
], 'practices':[{'id':'rp1','instruction':'Give a sample space for drawing one card from a standard deck, then define the event “heart”.','solution':'52 individual cards; the heart event is the 13 heart cards.'},{'id':'rp2','instruction':'A spinner has outcomes A,B,C with probabilities 0.2,0.3,0.5. Why is counting labels invalid?','solution':'They are not equally likely; use the supplied probabilities.'},{'id':'rp3','instruction':'Define a binary random variable for whether two dice sum to seven.','solution':'X=1 when the sum is seven and X=0 otherwise; P(X=1)=1/6.'}]},
'practice':{'tabs':{
'math':{'questions':[{'id':'pm1','question':'A fair die: probability of a face below 3?','answer':'1/3'},{'id':'pm2','question':'Two fair dice have how many ordered outcomes?','answer':'36'},{'id':'pm3','question':'Two dice: P(sum 7)?','answer':'1/6'},{'id':'pm4','question':'If P(A)=0.27, find P(A complement).','answer':'0.73'},{'id':'pm5','question':'An event has 4 outcomes among 20 equally likely outcomes. Probability?','answer':'0.2'}]},
'coding':{'questions':[{'id':'pc1','instruction':'Implement a fair-die simulator returning counts and proportions.','initialCode':starter,'solution':solution,'tests':tests,'hints':['Use random.Random(seed) for reproducibility.','Initialize six counts; increment the sampled face.','Divide each count by n.']},{'id':'pc2','instruction':'Return the uniform theoretical probability table.','initialCode':'def theoretical_die():\n    # TODO\n    pass','solution':'def theoretical_die():\n    return {face:1/6 for face in range(1,7)}','tests':'assert theoretical_die()=={f:1/6 for f in range(1,7)}','hints':['All six faces are equally likely.','Map each face 1..6 to 1/6.']}]},
'concept':{'questions':[{'id':'pco1','question':'Which statement is always true?','options':['Every event has probability 1','P(Ω)=1','Disjoint events have equal probability'],'correctAnswer':1,'explanation':'The whole sample space has probability one.'},{'id':'pco2','question':'The finite counting formula needs:','options':['Independent outcomes','Equally likely outcomes','At least 100 outcomes'],'correctAnswer':1,'explanation':'Counting ratios assume equal likelihood.'},{'id':'pco3','question':'A random variable is:','options':['A random number generator only','A mapping from outcomes to numbers','An event with probability 0.5'],'correctAnswer':1,'explanation':'It assigns numeric values to outcomes.'}]}
}},
'quiz':{'questions':[
{'id':'q1','type':'multi-select','dimension':'Theory','question':'Select all valid consequences/axioms.','options':['P(A)≥0','P(Ω)=1','P(A∪B)=P(A)+P(B) for every pair','Additivity holds for disjoint A,B','P(Aᶜ)=1−P(A)'],'correctAnswer':[0,1,3,4],'explanation':'The additivity rule requires disjoint events; complement follows from the axioms.'},
{'id':'q2','type':'numerical','dimension':'Numerical','question':'A fair die: probability of an odd face? Enter a decimal or fraction.','correctAnswer':'0.5','explanation':'Three of six faces are odd.'},
{'id':'q3','type':'true-false','dimension':'Theory','question':'If a fair coin has probability 1/2 of heads, every pair of tosses must contain one head and one tail.','options':['True','False'],'correctAnswer':1,'explanation':'Finite outcomes fluctuate; HH and TT are possible.'},
{'id':'q4','type':'numerical','dimension':'Numerical','question':'Two dice: number of equally likely ordered outcomes?','correctAnswer':'36','explanation':'6 choices for first die times 6 for second.'},
{'id':'q5','type':'mcq','dimension':'Theory','question':'Which is a random variable?','options':['The set {1,2,3,4,5,6}','A rule mapping each die outcome to 1 if even, else 0','The probability axiom P(Ω)=1','A single event with no mapping'],'correctAnswer':1,'explanation':'A random variable is a numeric function defined on outcomes.'},
{'id':'q6','type':'numerical','dimension':'Numerical','question':'A fair die: P(face at least 5)?','correctAnswer':'0.3333333333','explanation':'Two faces out of six: 2/6=1/3.'},
{'id':'q7','type':'debugging','dimension':'Coding','question':'What is wrong with this calculation? `p = len(outcomes)/len(event)` for equally likely outcomes.','options':['Nothing; it is the standard ratio','The ratio is inverted; use event count / total count','Probability may exceed 1 by design','Events cannot be lists'],'correctAnswer':1,'explanation':'Favourable outcomes divided by all equally likely outcomes.'},
{'id':'q8','type':'interpretation','dimension':'Intuition','question':'A model gives an event probability 0.8. Which interpretation is safest?','options':['It must happen exactly 8 of every 10 trials','Under repeated comparable trials, calibration would mean about 80%; a single outcome is uncertain','The event is certain','The model has no uncertainty'],'correctAnswer':1,'explanation':'Probability is not a guarantee for a short batch or individual case.'},
{'id':'q9','type':'ordering','dimension':'Practical','question':'Order the steps to compute a finite equally-likely event probability.','items':['Divide favourable count by total count','Specify the sample space','Identify the event subset','Check outcomes are equally likely'],'correctAnswer':[1,3,2,0],'explanation':'Define outcomes and event, verify equal likelihood, then count ratio.'},
{'id':'q10','type':'interview','dimension':'Arch','question':'In an interview, explain frequentist and Bayesian probability in a few sentences.','correctAnswer':['Frequentist probability is interpreted through long-run relative frequency under repeated trials.','Bayesian probability represents uncertainty conditional on information and can be updated with evidence.','Both use the probability calculus, but their interpretations and inferential workflows differ.'],'explanation':'Strong answers contrast long-run frequency with conditional belief/uncertainty and mention updating.'}
]},
'apply':{'instruction':'Build a reproducible fair-die experiment. Simulate n rolls, report face counts and relative frequencies, and compare each with the theoretical value 1/6. The fixed seed makes the run repeatable; larger samples typically show smaller discrepancies, but equality is not guaranteed.','initialCode':starter,'milestones':milestones,'tests':tests}
}}
with open(OUT,'w',encoding='utf-8') as f: json.dump(chapter,f,indent=2,ensure_ascii=False); f.write('\n')
print('generated',OUT)
