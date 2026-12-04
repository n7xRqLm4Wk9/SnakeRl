/* Original integer-frame fighting simulation; mirrored by ../env.py. */
(function(root){
'use strict';
const defaults={max_frames:1800,max_hp:1000,max_energy:100,threshold:3,domain_threshold:8,resistance_percent:50,decay_frames:0,domain_windup:24,domain_range:20,domain_hits:5,domain_interval:5,domain_damage:35,domain_cooldown:360,domain_recovery:30,interrupt_recovery:24};
const moves={4:[0,60,9,10,8],5:[1,110,11,22,14],6:[2,70,45,24,9],9:[3,85,7,25,14]};
function initial(seed=0,config={},domainReady=false){const c={...defaults,...config};let f=x=>({x,y:0,hp:c.max_hp,energy:0,stun:0,cooldown:0,dodge:0,blocking:false,facing:1});let m=f(28),k=f(72);k.energy=domainReady?c.max_energy:0;return {seed,frame:0,mahoraga:m,sukuna:k,adapt:[0,0,0,0,0],wheel:[false,false,false,false,false],domain_windup:0,domain_active:0,domain_cooldown:0,domain_phase:0,domain_hits_landed:0,domain_interrupted:0,domain_avoided_hits:0,history:[],done:false,result:null};}
function step(s,ma,sa,config={}){const c={...defaults,...config};if(s.done)throw Error('episode finished');if(!Number.isInteger(ma)||!Number.isInteger(sa)||ma<0||ma>10||sa<0||sa>10)throw Error('invalid action');const m=s.mahoraga,k=s.sukuna;s.frame++;
for(const f of [m,k]){for(const key of ['stun','cooldown','dodge'])f[key]=Math.max(0,f[key]-1);f.blocking=false;f.y=Math.max(0,f.y-1)}
s.domain_cooldown=Math.max(0,s.domain_cooldown-1);m.facing=m.x<=k.x?1:-1;k.facing=-m.facing;
if(c.decay_frames&&s.frame%c.decay_frames===0)for(let i=0;i<5;i++){s.adapt[i]=Math.max(0,s.adapt[i]-1);s.wheel[i]=s.adapt[i]>=(i===4?c.domain_threshold:c.threshold)}
s.history=[...s.history,sa].slice(-8);
function hurt(target,attacker,typ,damage,stun,unblockable=false){if(!unblockable&&target.dodge>0)return false;if(!unblockable&&target.blocking&&typ!==3)damage=Math.floor(damage/4);if(target===m){if(s.wheel[typ])damage=Math.floor(damage*(100-c.resistance_percent)/100);s.adapt[typ]++;s.wheel[typ]=s.adapt[typ]>=(typ===4?c.domain_threshold:c.threshold)}target.hp=Math.max(0,target.hp-damage);target.stun=Math.max(target.stun,stun);attacker.energy=Math.min(c.max_energy,attacker.energy+5);if(target===k&&s.domain_windup>0){s.domain_windup=0;k.stun=Math.max(k.stun,c.interrupt_recovery);s.domain_interrupted++}return true}
for(const [f,a] of [[m,ma],[k,sa]]){if(!f.stun&&a===7)f.blocking=true;if(!f.stun&&a===8&&!f.cooldown){f.dodge=6;f.cooldown=16}}
for(const [f,op,action,isS] of [[m,k,ma,false],[k,m,sa,true]]){if(f.stun||(isS&&(s.domain_windup||s.domain_active)))continue;if(action===1)f.x=Math.max(0,f.x-2);else if(action===2)f.x=Math.min(100,f.x+2);else if(action===3&&f.y===0)f.y=12;else if(action===7)f.blocking=true;else if(action===8&&!f.cooldown){f.dodge=6;f.cooldown=16}else if(action===10&&isS&&!f.cooldown&&!s.domain_cooldown&&f.energy>=c.max_energy){f.energy=0;s.domain_windup=c.domain_windup;s.domain_cooldown=c.domain_cooldown}else if(moves[action]&&!f.cooldown){let [typ,dmg,reach,cd,stun]=moves[action];f.cooldown=cd;if(Math.abs(f.x-op.x)<=reach&&Math.abs(f.y-op.y)<=6)hurt(op,f,typ,dmg,stun)}}
if(s.domain_windup){s.domain_windup--;if(!s.domain_windup){s.domain_active=c.domain_hits;s.domain_phase=0}}
if(s.domain_active){if(!s.domain_phase){if(Math.abs(m.x-k.x)<=c.domain_range){hurt(m,k,4,c.domain_damage,2,true);s.domain_hits_landed++}else s.domain_avoided_hits++;s.domain_active--;if(!s.domain_active)k.stun=Math.max(k.stun,c.domain_recovery)}s.domain_phase=(s.domain_phase+1)%Math.max(1,c.domain_interval)}
if(m.hp<=0||k.hp<=0||s.frame>=c.max_frames){s.done=true;s.result=m.hp>k.hp?'mahoraga':k.hp>m.hp?'sukuna':'draw'}return s}
function bot(s){let m=s.mahoraga,k=s.sukuna,d=Math.abs(m.x-k.x);if(s.domain_windup&&d<=11)return 4;if(s.domain_windup&&d<=22)return m.x<k.x?1:2;if(d>9)return m.x<k.x?2:1;return 4}
root.Fight={initial,step,bot,defaults};if(typeof module!=='undefined')module.exports=root.Fight;
})(typeof globalThis==='undefined'?this:globalThis);
