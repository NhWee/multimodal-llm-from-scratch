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
   const v=Math.round(Math.max(0,Math.min(1,values[r][c]))*255),color=`rgb(${v},${v},${v})`;
   rect(s,x+c*cell,y+r*cell,cell,cell,color,C.line,.4);
  }
 };
 const heat=(v,limit)=>{
  const t=Math.min(1,Math.abs(v)/limit),a=v<0?[44,100,150]:[175,65,58];
  return '#'+a.map(c=>Math.round(248+(c-248)*t).toString(16).padStart(2,'0')).join('');
 };
 if(id.startsWith('feedback_code_')){
  const key=id.slice('feedback_code_'.length);
  const example=(await read('presentation/code_examples.json'))[key];
  heading(example.notebook,65,169,800);
  heading('Recorded output',905,169,310);
  rect(s,65,220,805,293,'#EDF3F7');
  const codeY=237,step=25,size=18,charWidth=10.8;
  example.lines.forEach((fragments,i)=>{
   const y=codeY+i*step;
   if(example.highlight.includes(i)){
    rect(s,65,y,805,25,'#D9EDEC');rect(s,65,y,3,25,C.teal);
   }
   text(s,String(i+1).padStart(2,'0'),74,y,37,25,15,C.muted,false,mono);
   fragments.forEach(f=>text(s,f.text,118+f.column*charWidth-6,y,
    f.text.length*charWidth+12.5,26,size,f.color,false,mono));
  });
  const result=(label,value,y,detail='')=>{
   text(s,label,905,y,310,30,19,C.muted);
   text(s,value,905,y+32,310,40,25,C.teal,true,mono);
   if(detail)text(s,detail,905,y+73,310,52,19,C.body);
  };
  let setup='';
  if(key==='patch'){
   const r=await read('notebooks/results/02_32_filters.json');
   result('L04 · Conv2d → 32 maps',`[${r.maps_shape.join(', ')}]`,220);
   result('L06 · flatten → N = 576','[1, 32, 576]',318);
   result('L07 · transpose → patch rows',`[${r.sequence_shape.join(', ')}]`,416);
   setup='Input: RGB pixels [1, 3, 336, 336] · P = 14 · D = 32';
  }else if(key==='training'){
   const r=await read('notebooks/results/04_training_flow.json');
   result('Loss · step 1 → step 140',`${r.training.history[0].loss.toFixed(3)} → ${r.training.history.at(-1).loss.toFixed(4)}`,220);
   result('One filter weight · first update',`${r.first_step.patch_weight_before.toFixed(5)} → ${r.first_step.patch_weight_after.toFixed(5)}`,315);
   const checkpoints = [r.before.correct_probabilities[0], r.first_step.fixed_correct_probabilities[0], r.after.correct_probabilities[0]];
   text(s,'P(LEFT) on a clean synthetic image',905,411,310,48,19,C.muted);
   text(s,checkpoints.map(p=>(p*100).toFixed(1)+'%').join(' → '),905,459,310,38,22,C.teal,true);
   text(s,'Before training, step 1, step 140',905,496,310,32,17,C.body);
   setup='Targets by input position    [V1, V2, V3, V4, BOS, Q, A]  →  [−100, −100, −100, −100, −100, answer, EOS]';
  }else if(key==='data'){
   const r=await read('notebooks/results/06_training_development.json');
   result('Original training data',`${r.runs.baseline.validation_correct} / 512 correct`,220);
   result('Varied brightness + contrast',`${r.runs.varied_brightness.validation_correct} / 512 correct`,334);
   text(s,'Same validation inputs;\nsame 140 training steps.',905,452,310,61,21,C.body);
   setup='Training branch of variable_batch · images − mask preserves the original noise';
  }else if(key==='video'){
   result('L02–03 · stack 4 RGB frames','[4, 3, 336, 336]',220);
   result('L07 · 576 vectors per frame','[4, 576, 32]',318);
   result('L08 · join the frame sequences','[1, 2304, 32]',416);
   setup='Input: cockatoo.mp4 · sample times [0, 1, 2, 3] seconds · random Conv2d weights';
  }else if(key==='matching'){
   const r=await read('notebooks/results/01_real_image_video.json');
   result('Mean video → cockatoo text',r.video_mean_scores[0].toFixed(3),220);
   result('Rocket image → rocket text',r.frame_and_image_scores[4][1].toFixed(3),324);
   text(s,'Cosine similarity\nNormalized 512-value vectors\nFour candidate descriptions',905,430,310,85,21,C.body);
   setup='Setup: pretrained CLIP ViT-B/32 + its processor · evaluation mode · four text prompts';
  }
  text(s,setup,65,524,1150,39,19,C.body);
  return;
 }
 switch(id){
 case 'feedback_talk_patch': {
  const r=await read('notebooks/results/07_rocket_photo_training.json');
  heading('Rocket photo',66,165,306);
  await pic(s,'feedback-results/rocket-crop.png',72,224,243,243);
  const cell=243/24;
  for(let k=1;k<24;k++){
   rect(s,72+k*cell,224,.65,243,'rgba(255,255,255,0.45)');
   rect(s,72,224+k*cell,243,.65,'rgba(255,255,255,0.45)');
  }
  rect(s,72+12*cell,224+12*cell,cell,cell,'none',C.teal,4);
  note('24 × 24 patch grid',66,479,306,23);
  arr(s,354,335);
  heading('One patch, enlarged',429,165,304);
  await pic(s,'media/run/image-patch.png',435,251,180,180);
  note('P300 · 14 × 14 RGB pixels',429,479,349,22);
  arr(s,738,335);
  heading('One patch vector',817,165,390);
  text(s,'32 filters',817,250,373,56,34,C.navy,true);
  text(s,'32 values for P300',817,319,390,53,31,C.teal,true);
  const pair=r.p300_first_features.map(v=>v.toFixed(3)).join(', ');
  text(s,'['+pair+', …]',817,396,390,52,25,C.body,false,mono);
  break;
 }
 case 'feedback_talk_question': {
  const r=await read('notebooks/results/07_rocket_photo_training.json');
  const [,count,width]=r.patch_shape;
  const projected=r.projected_shape[2];
  heading('The same rocket patches',65,174,416);
  await pic(s,'feedback-results/rocket-crop.png',72,243,165,165);
  text(s,count+' vectors',66,421,340,48,28,C.navy,true);
  text(s,width+' values per patch',66,469,340,44,24,C.body);
  arr(s,355,320);
  heading('Vision encoder + projector',407,174,410);
  text(s,'Patch context',407,259,390,55,29,C.navy,true);
  text(s,width+' → '+projected+' values',407,331,400,69,40,C.teal,true);
  text(s,'Same projector at every patch',407,427,415,56,23,C.body);
  arr(s,818,320);
  heading('Decoder input',900,174,312);
  text(s,count+' patch vectors',900,251,320,54,28,C.navy,true);
  text(s,'+ start token\n+ question token',900,309,318,93,26,C.body);
  text(s,'“Which half is brighter?”',900,428,314,65,22,C.teal,true);
  break;
 }
 case 'feedback_talk_update': {
  const r=await read('notebooks/results/07_rocket_photo_training.json');
  heading('Label from the photo',65,169,507);
  await pic(s,'feedback-results/rocket-crop.png',74,230,190,190);
  rect(s,168,230,2,190,C.white);
  text(s,'Mean brightness',286,243,265,37,22,C.muted);
  ['Left','Right'].forEach((v,i)=>text(s,v+'    '+r.half_means[i].toFixed(3),286,295+50*i,260,43,25,C.navy,true));
  text(s,'Correct answer   LEFT',66,444,494,55,31,C.teal,true);
  rect(s,584,176,2,327,C.line);
  heading('Probability of LEFT on this photo',622,169,585);
  const values=[r.probabilities[r.left_index],r.after_one_step_left_probability];
  values.forEach((v,i)=>{
   const y=243+i*101;
   text(s,i?'After one update':'Before training',623,y,318,38,23,C.body);
   rect(s,630,y+49,359*values[i]/.15,15,i?C.teal:C.blue);
   text(s,(v*100).toFixed(2)+'%',1016,y+12,183,61,34,i?C.teal:C.navy,true,mono,'right');
  });
  text(s,'Training pair: original (LEFT) and mirror image (RIGHT)',622,444,594,64,22,C.body);
  break;
 }
 case 'feedback_talk_ranking': {
  const run=await read('notebooks/results/01_real_image_video.json');
  const labels=['Cockatoo','Rocket launch','Dog','Car'];
  for(const [col,frame] of [0,3].entries()){
   const x=65+col*603;
   const top=run.frame_and_image_scores[frame].map((score,i)=>({name:labels[i],score})).sort((a,b)=>b.score-a.score).slice(0,2);
   heading('Frame at '+frame+' s',x,160,522);
   await pic(s,'media/run/frame-'+frame+'.jpg',x+6,224,246,139);
   for(const [j,entry] of top.entries()){
    text(s,entry.name,x+266,229+j*63,147,52,23,j?C.body:C.navy,!j);
    text(s,entry.score.toFixed(3),x+409,229+j*63,120,52,24,j?C.body:C.teal,!j,mono,'right');
   }
   line(x,397,525);
   text(s,'Lead over second place',x,422,345,60,23,C.body);
   text(s,(top[0].score-top[1].score).toFixed(4),x+345,419,185,65,31,C.teal,true,mono,'right');
  }
  text(s,'Cosine similarity · top two of four candidate captions shown',65,513,1150,35,20,C.muted);
  break;
 }
 case 'feedback_all_rgb_weights': {
  heading('32 different weight arrays · each tile: R | G | B',65,166,1140);
  await pic(s,'training-development/rgb-32-weights.png',65,211,1150,244);
  text(s,'Blue − / white 0 / red + · all tiles use the same color scale',65,451,1140,29,18,C.muted);
  heading('1. Initialize once',65,484,520);heading('2. Update during training',650,484,565);
  text(s,'Uniform draw: −0.04124 to +0.04124',65,525,550,31,21,C.body);
  text(s,'Loss → gradients → optimizer.step()',650,525,565,31,21,C.body);
  break;
 }
 case 'feedback_all_rgb_maps': {
  const r=await read('notebooks/results/06_training_development.json');
  text(s,'Same rocket image → 32 filters → 32 response maps, each 24 × 24',65,171,1140,44,25,C.navy,true);
  await pic(s,'training-development/rgb-32-responses.png',65,219,1150,334);
  text(s,`Shared scale: −${r.rgb_response_range.toFixed(2)} to +${r.rgb_response_range.toFixed(2)}`,845,180,360,30,16,C.muted,false,font,'right');
  break;
 }
 case 'feedback_training_recipe': {
  const photo=await read('notebooks/results/07_rocket_photo_training.json');
  heading('Same 336 × 336 RGB crop',65,162,413);
  await pic(s,'feedback-results/rocket-crop.png',72,221,228,228);
  const cell=228/24;
  for(let k=1;k<24;k++){
   rect(s,72+k*cell,221,.65,228,'rgba(255,255,255,0.45)');
   rect(s,72,221+k*cell,228,.65,'rgba(255,255,255,0.45)');
  }
  rect(s,72+12*cell,221+12*cell,cell,cell,'none',C.teal,3);
  text(s,'24 × 24 patches · P300 outlined',65,462,398,54,22,C.body);
  heading('Model input from slide 7',505,162,704);
  text(s,'576 patch vectors × 32 filter outputs',505,219,702,50,29,C.teal,true);
  const first=photo.p300_first_features.map(v=>v.toFixed(4)).join(', ');
  text(s,`P300 = [${first}, …]`,505,274,702,44,23,C.navy,false,mono);
  text(s,'All 576 rows enter the vision encoder in patch order.',505,320,706,42,22,C.body);
  line(505,383,698);
  heading('Answer label from the photo',505,397,708);
  text(s,`Mean brightness     Left ${photo.half_means[0].toFixed(3)}     Right ${photo.half_means[1].toFixed(3)}`,505,448,700,42,22,C.body);
  text(s,'Which half is brighter?   →   LEFT',505,497,705,49,26,C.teal,true);
  break;
 }
 case 'feedback_learned_filters': {
  const r=await read('notebooks/results/06_training_development.json');
  heading('All 32 grayscale filters · left: initial · right: after 140 steps',65,171,1140);
  await pic(s,'training-development/trained-32-filters.png',65,222,1150,330);
  text(s,`4 × 4 per filter · common scale ±${r.trained_filter_range.toFixed(3)}`,720,180,490,30,16,C.muted,false,font,'right');
  break;
 }
 case 'feedback_data_improvement': {
  const r=await read('notebooks/results/06_training_development.json');
  const base=r.runs.baseline,aug=r.runs.varied_brightness;
  text(s,'Two fresh runs start with identical weights and train for 140 updates each.',65,150,1148,43,25,C.navy,true);
  text(s,'Training images',65,201,535,33,22,C.muted,true);
  text(s,'Correct answers on the same 512 images',680,201,535,33,22,C.muted,true);
  text(s,'Baseline',65,236,200,42,25,C.navy,true);text(s,'Dark 0 · bright 1',260,236,325,42,25,C.body);
  text(s,'Varied',65,298,200,42,25,C.teal,true);text(s,'Base 0–0.4 · contrast 0.1–0.6',260,298,340,72,23,C.body);
  text(s,'Noise standard deviation: 0.08 in both runs',65,390,535,64,23,C.body);
  for(let i=0;i<2;i++){
   const v=[base,aug][i],y=255+i*98,accuracy=v.validation_correct/512;
   text(s,i?'Varied':'Baseline',680,y-6,150,43,24,C.navy,true);
   rect(s,845,y+6,225,28,C.light);rect(s,845,y+6,225*accuracy,28,i?C.teal:C.blue);
   text(s,`${v.validation_correct} / 512`,1080,y-6,135,42,23,i?C.teal:C.navy,true);
  }
  const missed=(await read('notebooks/results/05_input_examples.json')).examples[4];
  tinyImage(missed.input,70,453,58);
  text(s,'Same image · left 0.7, right 0.3',147,460,510,43,23,C.navy,true);
  text(s,`P(LEFT)   ${(100*base.fixed_correct_probabilities[4]).toFixed(1)}% → ${(100*aug.fixed_correct_probabilities[4]).toFixed(1)}%`,680,476,535,42,27,C.teal,true);
  text(s,'Both runs use the same LEFT / RIGHT label rule, cross-entropy loss and AdamW optimizer.',65,526,1140,31,20,C.muted);
  break;
 }
 case 'feedback_image_recap': {
  const projection=await read('notebooks/results/02_32_filters.json');
  const photo=await read('notebooks/results/07_rocket_photo_training.json');
  const [,patchCount,featureCount]=projection.sequence_shape;
  heading('Image input',65,164,330);
  heading('What the filters do',478,164,360);
  heading('Recorded output',887,164,328);
  line(65,219,1150);

  await pic(s,'feedback-results/rocket-crop.png',70,248,115,115);
  text(s,'Rocket photo',201,256,255,46,25,C.navy,true);
  text(s,'336 × 336 RGB pixels',201,306,255,38,21,C.body);
  text(s,'Initial RGB filters',478,250,384,46,25,C.navy,true);
  text(s,'All 32 filters measure each\n14 × 14 RGB patch.',478,295,384,67,22,C.body);
  text(s,`${patchCount} patch embeddings`,887,250,328,46,25,C.teal,true);
  text(s,`${featureCount} values per patch`,887,303,328,44,22,C.body);
  line(65,384,1150);

  await pic(s,'feedback-results/rocket-crop.png',70,412,112,112);
  text(s,'Same RGB patches',201,412,270,46,24,C.navy,true);
  text(s,'“Which half is brighter?”',201,464,265,56,21,C.body);
  text(s,'One training update',478,412,384,46,25,C.navy,true);
  text(s,'Answer loss reaches the same\n32 RGB filters.',478,460,384,72,21,C.body);
  text(s,'P(LEFT) on the original',887,412,328,46,25,C.teal,true);
  const pLeft=photo.probabilities[photo.left_index];
  text(s,`${(100*pLeft).toFixed(2)}% → ${(100*photo.after_one_step_left_probability).toFixed(2)}%\nbefore → after one step`,887,460,328,72,22,C.body);
  break;
 }
 case 'feedback_development_plan': {
  const heads=['Data coverage','Model size','Training','Final evaluation'];
  const descriptions=['Vary brightness,\ncontrast and noise','Compare patch size,\nfilter count and layers','Compare learning rates\nand training steps','Repeat with more seeds;\nuse a held-out test set'];
  const checks=['Accuracy by condition','Accuracy + tokens + cost','Validation loss + accuracy','Report errors and limits'];
  for(let i=0;i<4;i++){
   const x=65+i*290;
   heading(heads[i],x,184,270);
   rect(s,x,239,250,3,C.teal);
   text(s,descriptions[i],x,270,270,103,24,C.body);
   text(s,checks[i],x,421,270,84,23,C.teal,true);
  }
  text(s,'Keep the comparison inputs fixed; change one factor at a time.',65,523,1140,34,23,C.body);
  break;
 }
 case 'feedback_real_training_plan': {
  const xs=[65,460,855],w=350;
  ['Image–text pairs','Image + question + answer','Video + temporal labels'].forEach((v,i)=>heading(v,xs[i],171,w));
  const inputs=['A photo + its description','A photo + question + answer','Ordered frames + action / order'];
  const tasks=['Learn image–text alignment','Learn visual answer prediction','Learn changes across time'];
  const modules=['Vision + text encoders','Vision + projector + decoder','Frame features + temporal model'];
  for(let i=0;i<3;i++){
   block(s,inputs[i],xs[i],241,w,78,C.white,23);
   text(s,'↓',xs[i]+145,323,50,40,28,C.teal,true,font,'center');
   block(s,tasks[i],xs[i],371,w,78,C.mid,24);
   text(s,modules[i],xs[i],465,w,68,22,C.body);
  }
  break;
 }

 case 'feedback_overview': {
  heading('Text-only GPT',304,155,390);
  heading('TinyVLM',700,155,515);
  line(65,208,1150);
  const rows=[
   ['Embedding','Token ID → embedding lookup','Patch → 32 filter outputs\nQuestion token → embedding lookup'],
   ['Decoder context','“Every effort moves you”','576 patch vectors (rocket photo)\n+ start token + “Which half is brighter?”'],
   ['Target token','“forward”','LEFT'],
   ['Next-token loss','−ln P(forward | text)','−ln P(LEFT | image, question)'],
  ];
  rows.forEach(([label,earlier,now],i)=>{
   const y=216+i*85;
   text(s,label,65,y,227,68,24,C.navy,true);
   text(s,earlier,304,y,385,68,24,C.body);
   text(s,now,700,y,515,68,24,C.body);
   if(i<rows.length-1)line(65,y+77,1150);
  });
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
  text(s,'1 image    ·    3 color channels    ·    336 pixels high and 336 pixels wide',65,524,1140,33,23,C.body);
  break;
 }
 case 'feedback_filter_calculation': {
  const r=await read('presentation/assets/feedback-results/filter-explanation.json');
  text(s,'Input patch',65,148,255,33,22,C.navy,true);
  text(s,'588 pixel values from P300',65,182,292,32,19,C.body);
  arr(s,351,157);
  text(s,'Filter parameters',466,148,435,33,22,C.navy,true);
  text(s,'32 sets of random weights and biases',466,182,435,32,19,C.body);
  arr(s,890,157);
  text(s,'Patch embedding',972,148,244,33,22,C.teal,true);
  text(s,'32 computed values',972,182,244,32,19,C.body);
  await pic(s,'media/run/image-patch.png',65,306,145,145);
  text(s,'Patch P300',65,453,210,40,23,C.navy,true);
  text(s,'14 × 14 × 3',65,492,210,35,21,C.body);
  const xs=[270,466,608,750,910,1060], ws=[188,142,142,142,142,153];
  rect(s,xs[1],218,426,3,C.teal);
  text(s,'Top row of the patch · red channel',xs[1],223,426,37,22,C.teal,true,font,'center');
  ['Source','1st pixel','2nd pixel','3rd pixel','Bias','Output'].forEach((label,i)=>
   text(s,label,xs[i],263,ws[i],38,22,C.navy,true,font,i?'center':'left'));
  ['Pixel value','F00 weight','F01 weight'].forEach((label,i)=>{
   const y=304+i*53;
   text(s,label,xs[0],y,ws[0],42,23,C.navy,true);
   const values=i?r.filters[i-1].weights_first_three:r.pixels_first_three;
   values.forEach((value,j)=>text(s,value.toFixed(5),xs[j+1],y,ws[j+1],42,22,C.navy,false,mono,'center'));
   text(s,i?r.filters[i-1].bias.toFixed(5):'—',xs[4],y,ws[4],42,22,i?C.body:C.muted,false,mono,'center');
   text(s,i?r.filters[i-1].output.toFixed(4):'—',xs[5],y,ws[5],42,25,i?C.teal:C.muted,true,mono,'center');
   line(xs[0],y+46,940);
  });
  const f=r.filters[0];
  text(s,`F00 · first product     ${r.pixels_first_three[0].toFixed(5)} × ${f.weights_first_three[0].toFixed(5)} ≈ ${f.products_first_three[0].toFixed(5)}`,270,472,940,41,22,C.body,false,mono);
  text(s,`F00 · all 588 products summed     ${f.all_products_sum.toFixed(5)} + ${f.bias.toFixed(5)} ≈ ${f.output.toFixed(4)}`,270,515,940,41,21,C.teal,true,mono);
  break;
 }
 case 'feedback_patch_sequence': {
  const r=await read('presentation/assets/feedback-results/patch-response.json');
  heading('Image pixels',65,171,260);heading('One map per filter',385,171,360);heading('Patch embeddings',830,171,380);
  await pic(s,'feedback-results/rocket-crop.png',65,240,170,170);
  
  arr(s,278,302);
  for(let j=2;j>0;j--)rect(s,400+j*13,240-j*13,192,192,C.light,C.line,1);
  const lim=Math.max(...r.response.flat().map(Math.abs));
  r.response.forEach((row,y)=>row.forEach((v,x)=>rect(s,400+x*8,240+y*8,8,8,heat(v,lim))));

  text(s,'F00 uses the same weights at every patch',378,439,398,30,18,C.body);
  arr(s,710,302);
  const {patches} = await read('notebooks/results/05_input_examples.json');
  const inks = [C.dark, C.teal, '#94522E'];
  const columns = [818, 930, 1060];
  ['Patch','F00','F01'].forEach((name,i)=>text(s,name,columns[i],221,115,35,19,C.muted,true));
  patches.forEach((patch,i)=>{
   const y=267+i*48;
   rect(s,65+patch.col*170/24,240+patch.row*170/24,170/24,170/24,'none',inks[i],2);
   rect(s,400+patch.col*8,240+patch.row*8,8,8,'none',inks[i],2);
   text(s,'P'+patch.index,columns[0],y,106,40,23,inks[i],true);
   patch.outputs.slice(0,2).forEach((value,j)=>text(s,value.toFixed(3),columns[j+1],y,125,40,23,C.navy,false,mono));
  });
  text(s,'Three rows and two of the 32 features',818,419,401,42,19,C.muted);
  text(s,'[1, 3, 336, 336]',58,476,285,36,21,C.navy,true,mono);
  text(s,'[B, Ch, H, W]',58,513,285,30,20,C.muted,false,mono);
  text(s,'[1, 32, 24, 24]',378,476,330,36,21,C.navy,true,mono);
  text(s,'[B, D, H/P, W/P]',378,513,330,30,20,C.muted,false,mono);
  text(s,'[1, 576, 32]',830,476,380,36,24,C.teal,true,mono);
  text(s,'[B, N, D]',830,513,380,30,20,C.muted,false,mono);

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
  text(s,'Reassemble the raw pixels · error 0',65,481,540,49,28,C.teal,true);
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
  const r=(await read('notebooks/results/05_input_examples.json')).attention;
  heading('Input: 8 × 8 image',65,171,330);heading('P1 attention weights',445,171,610);
  note('Top-left patch (P1) reads all four positions · one trained attention head',65,210,1140,20);
  ['P1','P2','P3','P4'].forEach((v,j)=>text(s,v,445+j*140,242,125,33,21,C.muted,true,font,'center'));
  for(let i=0;i<2;i++){
   const y=290+i*120;
   tinyImage(r.inputs[i],65,y,88);
   rect(s,65,y,44,44,'none',C.teal,3);
   text(s,i?'Right bright':'Left bright',170,y+12,220,46,24,C.navy,true);
   arr(s,387,y+19);
   r.weights[i][0].forEach((v,j)=>{
    const col='#'+[0,125,130].map(c=>Math.round(248+(c-248)*v).toString(16).padStart(2,'0')).join('');
    block(s,v.toFixed(3),445+j*140,y+8,125,66,col,25);
   });
   text(s,'sum = 1',1020,y+14,190,46,23,C.body);
  }
  text(s,'P1 / P2: top row    P3 / P4: bottom row',65,514,600,35,20,C.muted);
  text(s,'Attention output = sum of weighted patch values',650,514,560,35,21,C.teal,true);
  break;
 }
 case 'feedback_decoder': {
  const t=await read('notebooks/results/07_rocket_photo_training.json');
  heading('The rocket photo, before training',65,162,570);
  await pic(s,'feedback-results/rocket-crop.png',75,230,108,108);
  text(s,'576 patch vectors + BOS + question',208,224,420,49,24,C.navy,true);
  text(s,'At the question position the decoder\nproduces 48 numbers (h).',208,279,440,65,22,C.body);
  heading('One logit per possible token',667,162,549);
  const tokens=['PAD','BOS','Question','LEFT','RIGHT','EOS'];
  tokens.forEach((token,i)=>{
   const x=667+(i%3)*180,y=222+Math.floor(i/3)*84;
   block(s,token+'  '+t.logits[i].toFixed(3),x,y,170,65,i===t.left_index?C.mid:C.light,20);
  });
  text(s,'Token score = dot product of h and its 48 output weights',65,357,582,57,20,C.body);
  const top=t.logits.indexOf(Math.max(...t.logits));
  text(s,`Argmax → ${tokens[top].toUpperCase()}     Label → ${tokens[t.left_index]}`,667,366,540,43,22,C.navy,true);
  line(65,421,1145);
  heading('Softmax over the six tokens',65,434,635);
  text(s,`P(LEFT) = exp(${t.logits[t.left_index].toFixed(4)}) / ${t.exp_sum.toFixed(4)} = ${(100*t.probabilities[t.left_index]).toFixed(2)}%`,65,488,620,53,22,C.teal,true,mono);
  heading('Use the label to select LEFT',715,434,498);
  text(s,`Loss = −ln(${t.probabilities[t.left_index].toFixed(5)}) ≈ ${t.single_answer_loss.toFixed(4)}`,715,488,498,53,24,C.teal,true,mono);
  break;
 }
 case 'feedback_training_loop': {
  const t=await read('notebooks/results/07_rocket_photo_training.json');
  heading('Same photo in both passes',65,153,420);
  await pic(s,'feedback-results/rocket-crop.png',70,211,168,168);
  const probe=t.f00_patches;
  for(const index of probe.indices){
   const x=70+index%24*7,y=211+Math.floor(index/24)*7;
   rect(s,x,y,7,7,'none',C.teal,2);
   block(s,'P'+index,x+11,y-7,68,27,C.white,15);
  }
  text(s,'576 RGB patches · 14 × 14 pixels each',65,382,409,37,20,C.body);
  heading('Filter F00',481,153,285);
  text(s,'Before step 1',783,154,192,42,23,C.navy,true,font,'right');
  text(s,'After step 1',995,154,203,42,23,C.navy,true,font,'right');
  const rows=[
   ['Top-left red weight', t.weight_before, t.weight_after, 5],
   ['Output on P'+probe.indices[0], probe.before[0], probe.after[0], 4],
   ['Output on P'+probe.indices[1], probe.before[1], probe.after[1], 4],
  ];
  rows.forEach(([label,before,after,places],i)=>{
   const y=211+i*54;
   text(s,label,481,y,290,42,22,C.body);
   text(s,before.toFixed(places),781,y,194,42,23,C.navy,false,mono,'right');
   text(s,after.toFixed(places),996,y,202,42,23,C.teal,true,mono,'right');
   line(481,y+46,716);
  });
  text(s,'Each output sums 588 pixel–weight products and adds F00’s bias.',481,373,721,45,20,C.body);
  line(65,427,1146);
  heading('One training batch: original photo (LEFT) + flipped photo (RIGHT)',65,437,1146);
  text(s,'Mean of answer loss and end-of-sequence loss',65,483,652,30,18,C.muted);
  text(s,`(${t.batch_answer_loss.toFixed(4)} + ${t.batch_eos_loss.toFixed(4)}) / 2 = ${t.batch_loss.toFixed(4)}`,65,513,660,37,22,C.navy,true,mono);
  text(s,`Gradient on this weight: ${t.gradient.toFixed(6)}\nAdamW applies the update.`,740,477,462,77,21,C.body);
  break;
 }
 case 'feedback_training_result': {
  const t=await read('notebooks/results/04_training_flow.json');
  const r=await read('notebooks/results/05_input_examples.json');
  heading('Same question: Which side is bright?',65,171,760);heading('Training loss',900,171,310);
  ['Clean','With noise','Lower contrast'].forEach((v,j)=>text(s,v,65+j*270,217,245,36,22,C.muted,true));
  for(let i=0;i<6;i++){
   const p=r.examples[i],col=Math.floor(i/2),row=i%2,x=65+col*270,y=270+row*130;
   tinyImage(p.input,x,y,72);
   text(s,'Target: '+p.target,x+82,y-7,175,32,20,C.navy,true);
   const predicted=p.prediction_id===3?'LEFT':p.prediction_id===4?'RIGHT':p.prediction;
   text(s,'Output: '+predicted,x+82,y+22,175,32,20,predicted===p.target?C.teal:'#B35443',true);
   text(s,`${(100*p.before_correct_probability).toFixed(1)}% →`,x+82,y+53,170,28,18,C.body);
   text(s,`${(100*p.after_correct_probability).toFixed(1)}%`,x+82,y+78,170,30,21,predicted===p.target?C.teal:'#B35443',true);
  }
  text(s,'Correct-token probability: before → after',65,524,815,32,22,C.body);
  rect(s,871,180,2,370,C.line);
  text(s,'2.1210 → 0.0035',900,224,310,42,25,C.teal,true);
  const base=468,scale=170/2.2;
  for(const v of [0,1,2]){line(923,base-v*scale,285);text(s,String(v),885,base-v*scale-14,35,28,17,C.muted,false,font,'right');}
  t.training.history.forEach((v,i)=>{
   rect(s,925+i*40,base-v.loss*scale,23,v.loss*scale,C.teal);
   text(s,String(v.step),916+i*40,475,42,30,16,C.muted,false,font,'center');
  });
  text(s,'Training step',917,514,280,35,20,C.body,false,font,'center');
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
  const run=await read('notebooks/results/01_real_image_video.json');
  const scores=run.frame_and_image_scores[0];
  heading('Contrastive Language–Image Pre-training',65,148,1145);
  text(s,'During training, CLIP compares each image with several captions and learns to rank its paired caption first.',65,193,1150,45,23,C.body);
  line(65,249,1148);

  await pic(s,'media/run/frame-0.jpg',72,289,190,107);
  text(s,'Video frame at 0 s',65,253,238,33,20,C.navy,true);
  text(s,'Candidate captions',65,413,275,35,22,C.navy,true);
  [0,1].forEach((j)=>{
   text(s,'“'+run.prompts[j]+'”',65,458+j*36,300,34,20,C.body);
  });

  block(s,'Image encoder',371,295,210,62,C.white,23);
  block(s,'Text encoder',371,459,210,62,C.white,23);
  arr(s,325,307);arr(s,325,471);
  arr(s,586,307);arr(s,586,471);
  block(s,'One frame vector',630,295,244,62,C.mid,23);
  block(s,'One vector per caption',630,459,244,62,C.mid,21);
  text(s,'49 image patches → 512 values',365,362,517,36,21,C.body,false,font,'center');
  text(s,'512 values per caption',623,522,262,32,19,C.body,false,font,'center');

  rect(s,900,326,2,165,C.teal);
  rect(s,874,326,28,2,C.teal);
  rect(s,874,489,28,2,C.teal);
  arr(s,901,389);
  text(s,'Cosine similarity',945,308,264,41,24,C.navy,true);
  ['Cockatoo','Rocket launch'].forEach((label,j)=>{
   const y=373+58*j;
   text(s,label,945,y,167,41,22,j===0?C.teal:C.body,j===0);
   text(s,scores[j].toFixed(3),1110,y,99,41,23,j===0?C.teal:C.navy,j===0,mono,'right');
  });
  break;
 }
 case 'feedback_clip_pairs': {
  const r=await read('notebooks/results/01_real_image_video.json');
  const inputs=[
   {label:'Frame at 0 s',file:'media/run/frame-0.jpg',scores:r.frame_and_image_scores[0]},
   {label:'Rocket photo',file:'photos/rocket.jpg',scores:r.frame_and_image_scores.at(-1)}
  ];
  heading('Cosine scores from our frozen model',65,165,660);
  text(s,'Caption',327,220,366,32,19,C.muted,true,font,'center');
  for(const [j,name] of ['Cockatoo','Rocket launch'].entries()){
   text(s,name,325+j*182,255,170,39,23,C.navy,true,font,'center');
  }
  for(const [i,input] of inputs.entries()){
   const y=310+i*96;
   await pic(s,input.file,65,y,103,64);
   text(s,input.label,170,y,148,64,22,C.navy,true);
   for(let j=0;j<2;j++){
    const x=325+j*182;
    rect(s,x,y,170,64,i===j?C.mid:C.light);
    text(s,input.scores[j].toFixed(3),x,y,170,64,27,i===j?C.teal:C.navy,i===j,mono,'center');
   }
  }
  rect(s,70,503,23,22,C.mid);
  text(s,'Paired image and caption',99,490,585,47,22,C.body);
  rect(s,723,186,2,345,C.line);
  heading('How pretraining uses each pair',757,165,470);
  text(s,'Image → caption',757,245,457,39,24,C.navy,true);
  text(s,'For the bird frame, select the cockatoo caption.',757,290,450,75,23,C.body);
  text(s,'Caption → image',757,383,457,39,24,C.navy,true);
  text(s,'For the cockatoo caption, select the bird frame.',757,428,450,75,23,C.body);
  break;
 }
 case 'feedback_text_matching': {
  const r=await read('notebooks/results/01_real_image_video.json'),names=['cockatoo','rocket launch','dog','car'];
  const xs=[260,450,640,830,1020];
  text(s,'Read down each column. The highest cosine score selects the caption for that image.',65,150,1145,37,21,C.body);
  heading('Caption',65,308,190);
  for(let i=0;i<5;i++){
   text(s,i<4?`${i} s`:'Rocket photo',xs[i],188,180,36,23,C.navy,true,font,'center');
   await pic(s,i<4?`media/run/frame-${i}.jpg`:'photos/rocket.jpg',xs[i]+10,225,160,90);
   const values=r.frame_and_image_scores[i],best=values.indexOf(Math.max(...values));
   for(let j=0;j<4;j++){
    const y=348+j*43;
    if(j===best)rect(s,xs[i],y,180,37,C.mid);
    text(s,values[j].toFixed(3),xs[i],y,180,37,24,j===best?C.teal:C.body,j===best,mono,'center');
   }
  }
  names.forEach((v,i)=>text(s,v,65,348+i*43,190,37,22,C.body));
  const gap=r.frame_and_image_scores.slice(0,4).map(row=>{
   const [first,second]=[...row].sort((a,b)=>b-a);
   return first-second;
  });
  text(s,`Lead over runner-up     0 s   ${gap[0].toFixed(4)}        3 s   ${gap[3].toFixed(4)}`,65,523,1140,35,22,C.navy,true,mono);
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
