import fs from 'node:fs/promises';
import path from 'node:path';

// These diagrams use saved notebook results. Tables and charts remain HTML
// objects in the standalone deck, with the data kept in JSON for reproduction.
export async function drawFeedbackDiagram(h, id) {
 const {root,s,C,text,rect,block,arr,pic,font,mono}=h;
 const read=async file=>JSON.parse(await fs.readFile(path.join(root,file),'utf8'));
 const note=(t,x,y,w,size=21)=>text(s,t,x,y,w,42,size,C.body);
 const heading=(t,x,y,w)=>text(s,t,x,y,w,43,26,C.navy,true);
 const line=(x,y,w)=>rect(s,x,y,w,2,C.line);
 const tinyImage=(values,x,y,size)=>{
  const cell=size/8;
  for(let r=0;r<8;r++)for(let c=0;c<8;c++){
   const v=Math.round(values[r][c]*255),color=`rgb(${v},${v},${v})`;
   rect(s,x+c*cell,y+r*cell,cell,cell,color,C.line,.4);
  }
 };
 const heat=(v,limit)=>{
  const t=Math.min(1,Math.abs(v)/limit),a=v<0?[44,100,150]:[175,65,58];
  return '#'+a.map(c=>Math.round(248+(c-248)*t).toString(16).padStart(2,'0')).join('');
 };
 switch(id){
 case 'feedback_overview': {
  const labels=['Image','Patch\nprojection','Vision\nencoder','Projector','Text\ndecoder'];
  const xs=[65,295,525,755,985];
  for(let i=0;i<5;i++){
   block(s,labels[i],xs[i],240,195,94,i===3?C.mid:C.white,25);
   if(i<4)arr(s,xs[i]+198,267);
  }
  ['Pixels','Local features','Spatial context','Decoder width','Answer tokens'].forEach((t,i)=>
   text(s,t,xs[i],346,195,54,21,C.body,false,font,'center'));
  block(s,'Question',985,443,195,62,C.gray,23);
  rect(s,1180,473,30,2,C.teal);rect(s,1208,286,2,189,C.teal);
  rect(s,1180,286,30,2,C.teal);text(s,'←',1177,267,38,40,28,C.teal,true,font,'center');
  text(s,'Training: compare the answer with the target, then update weights',65,461,850,66,25,C.teal,true);
  break;
 }
 case 'feedback_preprocess': {
  heading('Original JPEG',65,171,300);heading('Resize and center crop',445,171,360);heading('RGB pixel tensor',870,171,345);
  await pic(s,'photos/rocket.jpg',65,249,270,180);
  arr(s,360,308);
  await pic(s,'feedback-results/rocket-crop.png',455,231,200,200);
  arr(s,755,308);
  const fills=['#F2D7D2','#D9E8DE','#D9E6F0'];
  for(let i=2;i>=0;i--)block(s,['R','G','B'][i],885+i*27,265-i*23,148,143,fills[i],30);
  text(s,'G',1060,239,35,35,23,C.navy,true);text(s,'B',1087,216,35,35,23,C.navy,true);
  note('640 × 427 px',65,444,300,24);
  text(s,'Resize to 504 × 336\nCrop to 336 × 336',445,440,360,72,22,C.body);
  text(s,'[1, 3, 336, 336]',860,439,355,42,24,C.teal,true,mono);
  text(s,'[B, Ch, H, W]',860,485,355,32,20,C.muted,false,mono);
  text(s,'RGB values scaled to [0, 1]',65,524,1140,33,23,C.body);
  break;
 }
 case 'feedback_filter_calculation': {
  const r=await read('notebooks/results/02_32_filters.json');
  heading('Input patch',65,171,250);heading('Weighted sums and bias',359,171,515);heading('Output vector',940,171,275);
  await pic(s,'media/run/image-patch.png',85,245,160,160);
  note('14 × 14 RGB pixels',65,417,260,23);note('588 components',65,458,260,23);
  arr(s,302,310);
  const cols=[359,425,513,601,689,777];
  ['Filter','R','G','B','Bias','Output'].forEach((t,i)=>text(s,t,cols[i],250,i?88:66,35,19,C.muted,true,font,'center'));
  for(let f=0;f<2;f++){
   const y=298+f*75;
   line(360,y+57,505);
   text(s,'F0'+f,359,y,66,48,20,C.navy,true,font,'center');
   const vals=[...r.channel_sums[f],r.bias[f],r.selected_outputs[f]];
   vals.forEach((v,j)=>text(s,v.toFixed(3),425+j*88,y,88,48,18,j===4?C.teal:C.navy,j===4,mono,'center'));
  }
  text(s,'Output = Σ(pixel × weight) + bias',359,455,515,75,23,C.body);
  arr(s,884,310);
  r.selected_outputs.slice(0,6).forEach((v,i)=>block(s,`F0${i}\n${v.toFixed(3)}`,940+(i%2)*132,245+Math.floor(i/2)*81,121,71,C.light,22));
  text(s,'First 6 of 32 values',940,499,275,38,20,C.body,false,font,'center');
  text(s,'32 filters, each with 588 weights + bias',359,212,515,32,19,C.muted);
  break;
 }
 case 'feedback_patch_sequence': {
  const r=await read('presentation/assets/feedback-results/patch-response.json');
  heading('RGB image',65,171,260);heading('32 response maps',385,171,330);heading('576 patch vectors',830,171,380);
  await pic(s,'feedback-results/rocket-crop.png',65,240,170,170);
  rect(s,65+12*170/24,240+12*170/24,170/24,170/24,'none',C.teal,2);
  arr(s,278,302);
  for(let j=2;j>0;j--)rect(s,400+j*13,240-j*13,192,192,C.light,C.line,1);
  const lim=Math.max(...r.response.flat().map(Math.abs));
  r.response.forEach((row,y)=>row.forEach((v,x)=>rect(s,400+x*8,240+y*8,8,8,heat(v,lim))));
  rect(s,400+12*8,240+12*8,8,8,'none',C.teal,2);
  text(s,'F00 response: blue −, red +',385,438,330,37,20,C.body);
  arr(s,710,302);
  const rows=['P0','P1','…','P300','…','P575'];
  rows.forEach((label,i)=>{
   const y=233+i*31;
   text(s,label,815,y,75,30,18,C.muted,true,font,'right');
   if(label==='…'){text(s,'⋮',1014,y,50,30,22,C.muted,false,font,'center');return;}
   for(let j=0;j<32;j++)rect(s,895+j*9,y,7.8,27,label==='P300'?C.teal:C.mid);
  });
  text(s,'[1, 3, 336, 336]',58,476,285,36,21,C.navy,true,mono);
  text(s,'[B, Ch, H, W]',58,513,285,30,20,C.muted,false,mono);
  text(s,'[1, 32, 24, 24]',378,476,330,36,21,C.navy,true,mono);
  text(s,'[B, D, H/P, W/P]',378,513,330,30,20,C.muted,false,mono);
  text(s,'[1, 576, 32]',830,476,380,36,24,C.teal,true,mono);
  text(s,'[B, N, D]',830,513,380,30,20,C.muted,false,mono);
  text(s,'flatten(2), then transpose(1,2)',750,425,460,36,20,C.body,false,mono);
  break;
 }
 case 'feedback_patch_context': {
  const r=await read('notebooks/results/03_patch_size_context.json');
  heading('Split and retain all patches',65,171,540);heading('Retain one region only',680,171,535);
  for(let i=0;i<2;i++){
   const x=65+i*265,P=[14,7][i],n=336/P;
   await pic(s,'feedback-results/rocket-crop.png',x,235,180,180);
   for(let k=1;k<n;k++){rect(s,x+k*180/n,235,.5,180,C.white);rect(s,x,235+k*180/n,180,.5,C.white);}
   text(s,`P=${P}: ${n*n} patches`,x,424,240,40,22,C.navy,true);
  }
  text(s,'Reconstruction max error: 0',65,481,540,49,28,C.teal,true);
  rect(s,624,185,2,350,C.line);
  await pic(s,'feedback-results/rocket-crop.png',680,235,180,180);
  await pic(s,'feedback-results/rocket-region-14.png',975,235,180,180);
  text(s,'336 × 336 crop',680,424,240,36,22,C.navy,true);
  text(s,'14 × 14 crop',975,424,240,36,22,C.navy,true);
  text(s,'Top: rocket launch ('+Math.max(...r.crop_scores[0]).toFixed(3)+')',680,466,290,37,20,C.body);
  text(s,'Top: dog ('+Math.max(...r.crop_scores.at(-1)).toFixed(3)+')',975,466,240,37,20,C.body);
  text(s,'Same CLIP P=32, four candidate prompts',680,510,535,33,19,C.muted);
  break;
 }
 case 'feedback_encoder': {
  heading('Local patch features',65,171,310);heading('Position and attention',420,171,390);heading('Contextual features',900,171,315);
  await pic(s,'feedback-results/rocket-crop.png',65,244,196,196);
  rect(s,163,244,2,196,C.white);rect(s,65,342,196,2,C.white);
  for(let i=0;i<4;i++)block(s,'P'+(i+1),72+(i%2)*98,252+Math.floor(i/2)*98,45,31,C.bg,18);
  arr(s,318,314);
  block(s,'Patch vectors\n+ position vectors',425,234,320,92,C.white,25);
  block(s,'Global self-attention',425,358,320,82,C.mid,25);
  text(s,'↓',565,321,40,40,27,C.teal,true,font,'center');
  arr(s,808,314);
  for(let i=0;i<4;i++)block(s,'H'+(i+1),930,235+i*53,190,43,C.mid,22);
  note('Four positions shown',65,474,310,21);
  note('Each position can read all patches',420,474,410,21);
  note('One vector per position',900,474,315,21);
  break;
 }
 case 'feedback_decoder': {
  const t=await read('notebooks/results/04_training_flow.json');
  heading('Image',65,171,145);heading('Four visual vectors',230,171,510);heading('Text input',820,171,390);
  tinyImage(t.fixed_inputs[0][0],65,237,104);
  for(let i=0;i<4;i++)block(s,'V'+(i+1),230+i*110,250,100,63,C.mid,22);
  block(s,'BOS',820,250,110,63,C.gray,22);block(s,'Question',940,250,140,63,C.gray,22);
  note('8 × 8, left bright',65,345,250,20);
  note('BOS: Beginning of Sequence',820,318,390,19);
  text(s,'Q: Which side is bright?',820,358,390,31,20,C.body);
  text(s,'One decoder input',65,384,650,42,27,C.teal,true);
  ['V1','V2','V3','V4','BOS','Question'].forEach((v,i)=>block(s,v,65+i*132,435,120,63,i<4?C.mid:C.gray,22));
  arr(s,873,446);block(s,'GPT decoder',940,435,265,63,C.white,25);
  note('6 positions, each with width 48',65,508,710,24);
  text(s,'LEFT   '+(100*t.after.correct_probabilities[0]).toFixed(1)+'%',940,508,265,42,27,C.teal,true,font,'center');
  break;
 }
 case 'feedback_training_loop': {
  const t=await read('notebooks/results/04_training_flow.json');
  const xs=[65,360,660,960],ws=[225,240,230,245];
  const labs=['Image + question','Predict next-token\nprobabilities','Compare with\nLEFT or RIGHT','Answer error\n(cross-entropy)'];
  xs.forEach((x,i)=>{block(s,labs[i],x,225,ws[i],102,i===3?C.mid:C.white,24);if(i<3)arr(s,x+ws[i]+10,256);});
  text(s,'Forward computation',65,171,1140,43,25,C.navy,true);
  rect(s,1080,328,2,62,C.teal);rect(s,155,389,927,2,C.teal);
  text(s,'←',113,369,46,40,30,C.teal,true,font,'center');
  text(s,'Backward: how each weight affects the loss',300,342,740,40,24,C.teal,true);
  for(const x of [190,480,770,1065]){
   rect(s,x,391,2,25,C.teal);text(s,'↓',x-17,400,36,34,23,C.teal,true,font,'center');
  }
  const modules=['Patch filters','Vision encoder','Projector','GPT decoder'];
  modules.forEach((v,i)=>block(s,v,65+i*290,431,i===3?270:250,61,C.light,24));
  text(s,'optimizer.step(): update the trainable weights',65,493,1140,43,24,C.navy,true);
  text(s,`One filter coefficient: ${t.first_step.patch_weight_before.toFixed(5)} to ${t.first_step.patch_weight_after.toFixed(5)} after step 1`,65,533,1140,28,18,C.muted);
  break;
 }
 case 'feedback_training_result': {
  const t=await read('notebooks/results/04_training_flow.json');
  heading('Fixed input',65,171,170);heading('Correct-answer probability',235,171,430);heading('Batch training loss',735,171,475);
  for(let i=0;i<2;i++){
   const y=232+i*153;
   tinyImage(t.fixed_inputs[i][0],65,y,88);
   text(s,i?'RIGHT':'LEFT',65,y+91,150,32,20,C.navy,true);
   for(let j=0;j<2;j++){
    const value=(j?t.after:t.before).correct_probabilities[i],by=y+10+j*43;
    text(s,j?'After':'Before',225,by-3,90,32,20,C.body);
    rect(s,321,by+4,224,23,C.light);rect(s,321,by+4,224*value,23,j?C.teal:C.blue);
    text(s,(value*100).toFixed(1)+'%',550,by-4,112,38,23,j?C.teal:C.navy,j===1);
   }
  }
  const x0=776,base=460,scale=200/2.2;
  for(const value of [0,1,2]){
   line(768,base-value*scale,425);
   text(s,String(value),710,base-value*scale-14,55,28,18,C.muted,false,font,'right');
  }
  t.training.history.forEach((v,i)=>{
   rect(s,x0+i*59,base-v.loss*scale,33,v.loss*scale,C.teal);
   text(s,String(v.step),x0+i*59-12,467,57,30,18,C.muted,false,font,'center');
  });
  text(s,'Step',952,498,100,30,19,C.body,false,font,'center');
  text(s,t.training.history[0].loss.toFixed(4)+' to '+t.training.history.at(-1).loss.toFixed(4),735,214,475,43,27,C.teal,true);
  text(s,'Fresh synthetic samples: 256 / 256 correct',65,521,1140,35,23,C.body);
  break;
 }
 case 'feedback_sampling_budget': {
  const r=await read('notebooks/results/01_real_image_video.json');
  heading('Sampling',65,171,235);heading('Selected times in 0–4 seconds',305,171,590);heading('Patch tokens',955,171,260);
  for(let i=0;i<4;i++){
   await pic(s,'media/run/frame-'+i+'.jpg',310+i*140,235,105,59);
   text(s,i+' s',310+i*140,300,105,31,18,C.body,false,font,'center');
  }
  r.sampling.forEach((v,i)=>{
   const y=348+i*66;
   text(s,v.fps+' fps / '+v.frames+' frames',65,y,240,43,23,C.navy,true);
   rect(s,310,y+21,560,2,C.line);
   for(let j=0;j<v.frames;j++)rect(s,310+(j/v.fps)*140,y+7,6,31,C.teal);
   text(s,v.tokens.toLocaleString('en-US'),955,y,260,43,29,C.teal,true);
  });
  text(s,'Source: 20 fps. Each selected frame produces 576 patches.',65,524,1140,32,23,C.body);
  break;
 }
 case 'feedback_clip_path': {
  heading('Images or frames',65,171,300);heading('Pretrained encoders',325,171,350);heading('Normalized vectors',680,171,530);
  for(let i=0;i<4;i++)await pic(s,'media/run/frame-'+i+'.jpg',65+(i%2)*95,235+Math.floor(i/2)*57,87,49);
  note('4 frames, 224 × 224',65,350,250,20);
  block(s,'CLIP vision encoder',325,247,265,81,C.white,24);arr(s,282,268);arr(s,604,268);
  block(s,'4 × 512 features',680,247,230,81,C.mid,24);
  block(s,'Four candidate\ncaptions',65,439,220,80,C.gray,23);arr(s,282,459);
  block(s,'CLIP text encoder',325,439,265,80,C.white,24);arr(s,604,459);
  block(s,'4 × 512 features',680,439,230,80,C.mid,24);
  rect(s,945,287,2,193,C.teal);rect(s,912,287,33,2,C.teal);rect(s,912,478,33,2,C.teal);
  arr(s,947,355);block(s,'Cosine\nsimilarity',1000,328,205,104,C.white,26);
  text(s,'Pretraining aligns paired images and captions',65,386,840,40,23,C.teal,true);
  break;
 }
 case 'feedback_text_matching': {
  const r=await read('notebooks/results/01_real_image_video.json'),names=['cockatoo','rocket launch','dog','car'];
  heading('Video: mean of four frame vectors',65,171,580);heading('Rocket image',690,171,525);
  await pic(s,'media/run/frame-0.jpg',65,224,114,64);await pic(s,'photos/rocket.jpg',690,224,114,64);
  const sets=[r.video_mean_scores,r.frame_and_image_scores[4]],starts=[65,690];
  sets.forEach((values,col)=>{
   const x=starts[col],best=values.indexOf(Math.max(...values));
   for(let i=0;i<4;i++){
    const y=308+i*54;
    text(s,names[i],x,y-6,172,38,21,C.body);
    rect(s,x+180,y+3,265,23,C.light);
    rect(s,x+180,y+3,265*values[i]/.4,23,i===best?C.teal:C.blue);
    text(s,values[i].toFixed(3),x+451,y-8,86,42,23,i===best?C.teal:C.navy,i===best);
   }
  });
  text(s,'Cosine scores, not probabilities',65,528,1140,29,20,C.muted);
  break;
 }
 case 'feedback_destinations': {
  heading('Trained TinyVLM: 8 × 8 synthetic image and question',65,171,1140);
  const xs=[65,285,505,725,1000],ws=[165,165,165,205,205];
  ['Patch\nvectors','Vision\nencoder','Projector\n4 × 48','GPT decoder\n+ question','LEFT / RIGHT\nanswer'].forEach((v,i)=>{
   block(s,v,xs[i],238,ws[i],99,i===4?C.mid:C.white,23);
   if(i<4)arr(s,xs[i]+ws[i]+7,268);
  });
  heading('Pretrained CLIP: real images and video frames',65,389,1140);
  const x2=[65,345,690,1000],w2=[205,265,230,205];
  ['Image / frame','CLIP encoder','512-D\nembedding','Description\nranking'].forEach((v,i)=>{
   block(s,v,x2[i],455,w2[i],85,i===3?C.mid:C.white,24);
   if(i<3)arr(s,x2[i]+w2[i]+16,477);
  });
  break;
 }
 default: throw Error('Unknown feedback diagram '+id);
 }
}
