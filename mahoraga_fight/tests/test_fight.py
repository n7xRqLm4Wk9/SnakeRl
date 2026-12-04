import json, random, subprocess, unittest
from pathlib import Path
from mahoraga_fight.env import Config, FightEnv, initial, step
from mahoraga_fight.opponents import TRAIN_STYLES, HELD_OUT, choose
ROOT=Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
 def test_determinism_and_legality(self):
  a,b=initial(45),initial(45)
  for i in range(100):
   step(a,i%10,(i*3)%11);step(b,i%10,(i*3)%11)
  self.assertEqual(a,b)
  with self.assertRaises(ValueError): step(a,11,0)
  env=FightEnv(); env.reset(seed=8); self.assertEqual(len(env.step((0,0))),5)
 def test_wheel(self):
  c=Config(threshold=2);s=initial(0,c);s['mahoraga']['x']=s['sukuna']['x']=50
  def hit():
   s['sukuna']['cooldown']=0;s['sukuna']['stun']=0;step(s,0,4,c)
  hit();hit();self.assertTrue(s['wheel'][0]);hp=s['mahoraga']['hp'];hit();self.assertEqual(hp-s['mahoraga']['hp'],30)
 def test_domain_interrupt_range_unblockable(self):
  c=Config(domain_windup=4,domain_hits=2,domain_interval=1,domain_range=20)
  s=initial(0,c,True);s['mahoraga']['x']=48;s['sukuna']['x']=55;step(s,0,10,c);self.assertGreater(s['domain_windup'],0);step(s,4,0,c);self.assertEqual(s['domain_windup'],0);self.assertEqual(s['domain_interrupted'],1);self.assertGreater(s['sukuna']['stun'],0)
  s=initial(0,c,True);step(s,0,10,c)
  for i in range(7):step(s,0,0,c)
  self.assertEqual(s['domain_avoided_hits'],2);self.assertEqual(s['mahoraga']['hp'],1000)
  s=initial(0,c,True);s['mahoraga']['x']=s['sukuna']['x']=50;step(s,7,10,c)
  for i in range(7):step(s,7,0,c)
  self.assertEqual(s['domain_hits_landed'],2);self.assertEqual(s['mahoraga']['hp'],930);self.assertGreater(s['sukuna']['stun'],0)
 def test_styles(self):
  self.assertFalse(set(TRAIN_STYLES)&set(HELD_OUT))
  for st in TRAIN_STYLES+HELD_OUT:self.assertIn(choose(st,initial()),range(11))
 def test_python_js_parity(self):
  rng=random.Random(31); actions=[[rng.randrange(11),rng.randrange(11)] for _ in range(450)]
  # Exercise multiple scenarios, including interrupts, domain bursts and wheel turns.
  js="""const F=require(process.argv[1]);const v=JSON.parse(require('fs').readFileSync(0,'utf8'));let s=F.initial(v.seed,v.config,true),out=[];for(const a of v.actions){if(s.done)break;F.step(s,a[0],a[1],v.config);out.push(JSON.parse(JSON.stringify(s)))}process.stdout.write(JSON.stringify(out));"""
  config={'max_frames':500,'domain_windup':7,'domain_hits':3,'domain_interval':2}
  c=Config(**config);s=initial(12,c,True); out=[]
  import copy
  for a in actions:
   if s['done']:break
   step(s,*a,c);out.append(copy.deepcopy(s))
  got=subprocess.run(['node','-e',js,str(ROOT/'docs'/'engine.js')],input=json.dumps({'seed':12,'config':config,'actions':actions}),text=True,capture_output=True,check=True)
  self.assertEqual(out,json.loads(got.stdout))
 def test_web_assets(self):
  docs=ROOT/'docs'; m=json.loads((docs/'manifest.json').read_text()); self.assertEqual(m['scope'],'./');self.assertEqual(m['start_url'],'./')
  for icon in m['icons']: self.assertTrue(icon['src'].startswith('./'));self.assertTrue((docs/icon['src']).exists())
  sw=(docs/'sw.js').read_text();self.assertIn("'./weights.json'",sw);self.assertNotIn('https://',sw)
  subprocess.run(['node','--check',str(docs/'sw.js')],check=True)
if __name__=='__main__':unittest.main()
