// All values in these interactive diagrams are small, deterministic teaching examples.
(function(){
 const round=x=>Number(x).toFixed(2), token=(v,cls='')=>'<span class="lab-token '+cls+'">'+v+'</span>';
 const bars=(weights,labels)=>'<div class="lab-bars">'+weights.map((w,i)=>'<div class="lab-bar-row"><span>'+labels[i]+'</span><div class="lab-bar-track"><div class="lab-bar-fill" style="width:'+(100*w)+'%"></div></div><span>'+round(w)+'</span></div>').join('')+'</div>';
 const set=(host,key,html)=>{host.querySelector('[data-output="'+key+'"]').innerHTML=html};
 const ctl=(host,key)=>host.querySelector('[data-control="'+key+'"]').value;
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
 const softmax=s=>{const max=Math.max(...s);const es=s.map(x=>x===-Infinity?0:Math.exp(x-max));const total=es.reduce((a,b)=>a+b,0);return es.map(x=>x/total)};
 const positions=['V1','V2','V3','V4','BOS','Q','A'];
 const keys=[[1,0],[0.5,1],[-0.5,1],[1,-0.5]], values=[0.2,0.5,0.8,1.0];
 function attentionData(index,causal){const q=keys[index],scores=keys.map((k,i)=>causal&&i>index?-Infinity:dot(q,k)/Math.sqrt(2));const w=softmax(scores);return {q,scores,w,out:dot(w,values)}}
 function update(host){
  const id=host.dataset.lab;
  if(id==='temporal'){
   const frame=+ctl(host,'frame'),patch=+ctl(host,'patch'),enabled=ctl(host,'time')==='on';
   const content=[1,2],space=[[.1,.2],[.4,-.1]][patch],time=enabled?[[0,0],[.3,-.2],[.6,-.4]][frame]:[0,0];
   const out=content.map((v,i)=>v+space[i]+time[i]);
   set(host,'content','<div class="lab-big">content = <strong>[1.00, 2.00]</strong></div><div class="lab-mono">frame t = '+frame+'<br>patch p = '+patch+'</div>');
   set(host,'signals','<div class="lab-mono">space = ['+space.map(round).join(', ')+']<br>time  = ['+time.map(round).join(', ')+']</div>');
   set(host,'positioned','<div class="lab-big">x = <strong>['+out.map(round).join(', ')+']</strong></div><p>Identical content can receive different position signals.</p>');
  }else if(id==='pipeline_intro'){
   const t=+ctl(host,'text_length');
   set(host,'image_shape','<div class="lab-big">[1, 1, 8, 8] → <strong>[1, 4, 32]</strong></div>');
   set(host,'vision_shape','<div class="lab-big">[1, 4, 32] → <strong>[1, 4, 48]</strong></div>');
   set(host,'decoder_shape','<div class="lab-big">4 visual + '+t+' text<br>→ <strong>[1, '+(4+t)+', 48]</strong></div>');
  }else if(id==='convolution'){
   const img=[[0,0,1,5,6,6],[0,1,1,5,6,6],[1,1,2,6,7,7],[1,2,2,6,7,8],[2,2,3,7,8,8],[2,3,3,7,8,9]];
   const k=+ctl(host,'kernel'),stride=+ctl(host,'stride'),filter=ctl(host,'filter'),n=Math.floor((6-k)/stride)+1;
   const row=Math.min(+(host.dataset.row||0),n-1),col=Math.min(+(host.dataset.col||0),n-1);host.dataset.row=String(row);host.dataset.col=String(col);
   const kernel=Array.from({length:k},()=>Array.from({length:k},(_,j)=>filter==='mean'?1:(j===0?-1:j===k-1?1:0)));
   const divisor=filter==='mean'?k*k:1;
   const score=(r,c)=>{let total=0;for(let y=0;y<k;y++)for(let x=0;x<k;x++)total+=img[r*stride+y][c*stride+x]*kernel[y][x];return total/divisor};
   set(host,'image','<div class="conv-grid" style="--cols:6">'+img.flatMap((r,y)=>r.map((v,x)=>'<span class="conv-cell '+(y>=row*stride&&y<row*stride+k&&x>=col*stride&&x<col*stride+k?'in-window':'')+'" style="--shade:'+Math.round(244-v*17)+';color:'+(v>=7?'white':'#203c4d')+'">'+v+'</span>')).join('')+'</div>');
   set(host,'kernel','<div class="conv-kernel" style="--cols:'+k+'">'+kernel.flat().map(v=>'<span class="conv-weight">'+(filter==='mean'?'1/'+divisor:v)+'</span>').join('')+'</div>');
   let raw=score(row,col);set(host,'formula','<div class="conv-formula">Σ (pixel × weight) = <strong>'+round(raw)+'</strong></div>');
   const maxAbs=Math.max(1,...Array.from({length:n*n},(_,i)=>Math.abs(score(Math.floor(i/n),i%n))));
   set(host,'map','<div class="conv-grid conv-map" style="--cols:'+n+'">'+Array.from({length:n*n},(_,i)=>{let y=Math.floor(i/n),x=i%n,sel=y===row&&x===col;let v=score(y,x),strength=.10+.80*Math.abs(v)/maxAbs,color=strength>.58?'white':'#183c50',rgb=v<0?'74,66,116':'0,110,116';return '<button type="button" style="background:rgba('+rgb+','+strength+');color:'+color+'" class="conv-output '+(sel?'selected':'')+'" data-conv-row="'+y+'" data-conv-col="'+x+'" aria-label="Output row '+(y+1)+' column '+(x+1)+' value '+round(score(y,x))+'" aria-pressed="'+sel+'">'+round(score(y,x))+'</button>'}).join('')+'</div>');
   set(host,'result','<div class="conv-formula">Output: <strong>'+n+' × '+n+'</strong> · row '+(row+1)+', col '+(col+1)+'</div>');
  }else if(id==='projection'){
   const patches=[[.1,.3,.2,.9],[.2,.8,.2,.7],[.8,.4,.1,.1],[.9,.6,.7,.4]],idx=+ctl(host,'patch');
   const weights=ctl(host,'weights')==='edge'?[1,-1,1,-1]:[.25,.25,.25,.25];
   const features=patches.map(p=>dot(p,weights));const p=patches[idx];
   set(host,'pixels','<div class="lab-pixel-grid">'+p.map(x=>'<div class="lab-pixel" style="background:rgb('+Math.round(x*255)+','+Math.round(x*255)+','+Math.round(x*255)+');color:'+(x>.55?'#102a43':'white')+'">'+round(x)+'</div>').join('')+'</div>');
   set(host,'calculation','<div class="lab-mono">weights  ['+weights.join(', ')+']<br>pixels   ['+p.join(', ')+']</div><div class="lab-big">dot product = <strong>'+round(features[idx])+'</strong></div>');
   set(host,'features',features.map((v,i)=>token('P'+(i+1)+' : '+round(v),i===idx?'selected':'')).join(''));
  }else if(id==='vision'){
   const idx=+ctl(host,'query'),d=attentionData(idx,false);set(host,'tokens',keys.map((v,i)=>token('P'+(i+1),i===idx?'selected':'')).join('')+'<div class="lab-mono">values = [0.20, 0.50, 0.80, 1.00]</div>');
   set(host,'bars',bars(d.w,['P1','P2','P3','P4']));set(host,'result','<div class="lab-big">P'+(idx+1)+' reads all patches<br>output = <strong>'+round(d.out)+'</strong></div>');
  }else if(id==='sequence'){
   const count=+ctl(host,'count'),v=Array.from({length:count},(_,i)=>'V'+(i+1));
   set(host,'visual',v.map(x=>token(x)).join('')+'<div class="lab-big">shape <strong>[1, '+count+', 48]</strong></div>');set(host,'text',['BOS','Q','A'].map(x=>token(x,'text-token')).join('')+'<div class="lab-big">shape <strong>[1, 3, 48]</strong></div>');
   set(host,'combined','<div class="lab-mono">'+v.concat(['BOS','Q','A']).map((x,i)=>i+': '+x).join('  ')+'</div><div class="lab-big">shape <strong>[1, '+(count+3)+', 48]</strong></div>');
  }else if(id==='loss'){
   const p=ctl(host,'position'),selected=p==='q'?'Q':p==='a'?'A':'V1',target=p==='q'?'answer':p==='a'?'EOS':'−100';
   set(host,'sequence',positions.map(x=>token(x,x===selected?'selected':(x==='BOS'||x==='Q'||x==='A'?'text-token':''))).join(''));
   set(host,'target','<div class="lab-big">Input: <strong>'+selected+'</strong><br>Target: <strong>'+target+'</strong></div>');
   set(host,'explanation',p==='v'?'<div class="lab-big">This target is <strong>ignored</strong>.</div><p>The visual prefix remains visible to later positions.</p>':'<div class="lab-big">This target <strong>contributes</strong> to cross-entropy.</div><p>'+ (p==='q'?'Predict the answer after the question.':'Predict EOS after the answer.')+'</p>');
  }else if(id==='video'){
   const stride=+ctl(host,'stride'),npatch=+ctl(host,'patches'),indices=Array.from({length:6},(_,i)=>i),kept=indices.filter(i=>i%stride===0);
   const frame=(i,skip)=>'<span class="lab-frame '+(skip?'skipped':'')+'"><i style="left:'+(8+i*10)+'px"></i>t='+i+'</span>';
   set(host,'frames','<div class="lab-frame-row">'+indices.map(i=>frame(i,!kept.includes(i))).join('')+'</div>');set(host,'sampled','<div class="lab-frame-row">'+kept.map(i=>frame(i,false)).join('')+'</div>');
   set(host,'total','<div class="lab-big">'+kept.length+' frames × '+npatch+' patches<br>= <strong>'+(kept.length*npatch)+' visual tokens</strong></div>');
  }else if(id==='attention'){
   const idx=+ctl(host,'query'),d=attentionData(idx,ctl(host,'mask')==='causal');
   set(host,'scores','<div class="lab-mono">q = ['+d.q.join(', ')+']</div>'+d.scores.map((s,i)=>token('K'+(i+1)+': '+(s===-Infinity?'masked':round(s)),s===-Infinity?'masked':'')).join(''));
   set(host,'bars',bars(d.w,['V1','V2','V3','V4']));set(host,'result','<div class="lab-mono">values = [0.20, 0.50, 0.80, 1.00]</div><div class="lab-big">weighted sum = <strong>'+round(d.out)+'</strong></div>');
  }else if(id==='flash'){
   const step=+(host.dataset.step||0),scores=[1.2,-.4,.8,1.7],vals=[.2,.5,.8,1.0];
   let m=-Infinity,l=0,u=0;for(let b=0;b<step;b++){let tile=scores.slice(2*b,2*b+2),v=vals.slice(2*b,2*b+2),nm=Math.max(m,...tile),old=m===-Infinity?0:Math.exp(m-nm),ex=tile.map(x=>Math.exp(x-nm));l=old*l+ex.reduce((a,x)=>a+x,0);u=old*u+dot(ex,v);m=nm}
   set(host,'tiles','<div class="lab-tiles">'+[0,1].map(i=>'<div class="lab-tile '+(i<step?'active':'pending')+'">TILE '+(i+1)+'<br>scores '+scores.slice(2*i,2*i+2).join(', ')+'<br>values '+vals.slice(2*i,2*i+2).join(', ')+'</div>').join('')+'</div>');
   set(host,'state','<div class="lab-status">tiles processed: '+step+' / 2<br>max m = '+(step?round(m):'−∞')+'<br>normalizer l = '+round(l)+'<br>weighted sum = '+round(u)+'</div>');
   const full=dot(softmax(scores),vals);set(host,'result',step?'<div class="lab-big">'+(step===2?'Final':'Partial')+' output = <strong>'+round(u/l)+'</strong></div><p>'+ (step===2?'Direct softmax gives '+round(full)+'.':'The next tile can change the result.')+'</p>':'<div class="lab-big">Process the first tile<br>to initialize the state.</div>');
  }else if(id==='linear'){
   const t=+ctl(host,'step'),ks=[[1,.5],[.5,1],[1.2,.2],[.3,.9]],vs=[.2,.5,.8,1],q=[.8,1.1];let S=[0,0],z=[0,0];for(let i=0;i<=t;i++){S=S.map((x,j)=>x+ks[i][j]*vs[i]);z=z.map((x,j)=>x+ks[i][j])}const out=dot(q,S)/dot(q,z),weights=ks.slice(0,t+1).map(k=>dot(q,k)),pair=dot(weights,vs.slice(0,t+1))/weights.reduce((a,b)=>a+b,0);
   set(host,'input','<div class="lab-mono">φ(kₜ) = ['+ks[t].join(', ')+']<br>vₜ = '+round(vs[t])+'<br>φ(qₜ) = ['+q.join(', ')+']</div>');
   set(host,'state','<div class="lab-mono">S = ['+S.map(round).join(', ')+']<br>z = ['+z.map(round).join(', ')+']</div><p>State accumulates tokens 1 through '+(t+1)+'.</p>');
   set(host,'result','<div class="lab-big">state read = <strong>'+round(out)+'</strong></div><p>Pairwise kernel result = '+round(pair)+'.</p>');
  }
 }
 document.querySelectorAll('.lab').forEach(host=>{
  if(host.dataset.lab==='convolution')host.dataset.col='1';
  if(host.dataset.lab==='convolution')host.addEventListener('click',e=>{const b=e.target.closest('[data-conv-row]');if(!b)return;host.dataset.row=b.dataset.convRow;host.dataset.col=b.dataset.convCol;update(host);host.querySelector('[data-conv-row="'+host.dataset.row+'"][data-conv-col="'+host.dataset.col+'"]').focus()});
  host.querySelectorAll('select').forEach(c=>c.addEventListener('change',()=>update(host)));
  host.querySelectorAll('[data-action]').forEach(b=>b.addEventListener('click',()=>{let n=+(host.dataset.step||0);host.dataset.step=String(b.dataset.action==='reset'?0:b.dataset.action==='next'?Math.min(2,n+1):Math.max(0,n-1));update(host)}));
  update(host);
 });
})();
