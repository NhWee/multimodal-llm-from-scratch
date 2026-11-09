// Proposal-only layouts. The detailed teaching deck keeps its original scene.
export async function buildResearchPlanScene(root, data, presentation) {
  const C = { bg:'#F7FAFC', navy:'#102A43', body:'#344E5C', muted:'#587183', teal:'#007D82', line:'#B3CED3', white:'#FFFFFF' };
  const font = 'IBM Plex Sans', serif = 'Source Serif 4';
  function rect(s,x,y,w,h,fill,stroke='none',width=0) {
    s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:stroke,width}});
  }
  function text(s,value,x,y,w,h,size=23,color=C.navy,bold=false,f=font,align='left') {
    const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
    a.text=value;
    a.text.style={typeface:f,fontSize:size,color,bold,verticalAlignment:'middle',alignment:align,wrap:true};
  }
  function arrow(s,x,y,w=48) { text(s,'→',x,y,w,45,30,C.teal,false,font,'center'); }
  function node(s,label,x,y,w,h=80) {
    rect(s,x,y,w,h,C.white,C.line,1);
    text(s,label,x+8,y+4,w-16,h-8,24,C.navy,true,font,'center');
  }
  function caption(s,label,x,y,w=670) { text(s,label,x,y,w,30,16,C.muted,true); }
  function diagram(s,id) {
    if(id==='starting_point') {
      caption(s,'BOOK FOUNDATION',65,178);
      node(s,'Text',65,220,165); arrow(s,230,238);
      node(s,'Tokens',278,220,165); arrow(s,443,238);
      node(s,'GPT',491,220,165);
      rect(s,65,351,610,1,C.line);
      caption(s,'PROPOSED EXTENSION',65,373);
      rect(s,70,421,4,92,C.teal);
      text(s,'Images and video',88,415,275,45,27,C.navy,true);
      text(s,'New input representations',88,465,280,40,20,C.body);
      rect(s,390,421,4,92,C.teal);
      text(s,'Longer inputs',408,415,280,45,27,C.navy,true);
      text(s,'New questions about cost',408,465,285,40,20,C.body);
    } else if(id==='multimodal_plan') {
      caption(s,'PATH TO INVESTIGATE',65,178);
      node(s,'Images\nand video',65,260,180,108); arrow(s,245,290);
      node(s,'Visual\nrepresentation',293,260,200,108); arrow(s,493,290);
      node(s,'Language\nmodel',541,260,165,108);
      text(s,'Input choices',65,418,190,35,23,C.navy,true);
      text(s,'Shape · resolution · sampled frames',65,458,625,40,23,C.body);
    } else if(id==='attention_plan') {
      caption(s,'COMPARISON TARGETS',65,178);
      const labels=['Standard softmax','FlashAttention','Linear attention'];
      const subs=['Reference','Same attention function','Different formulation'];
      labels.forEach((label,i)=>{
        const y=226+i*91;
        rect(s,70,y+7,4,57,i===0?C.muted:C.teal);
        text(s,label,90,y,305,66,27,C.navy,true);
        text(s,subs[i],405,y,300,66,21,C.body);
        if(i<2)rect(s,90,y+79,598,1,C.line);
      });
      text(s,'Sweep the input length under fixed conditions',65,513,650,32,21,C.body);
    } else throw new Error('Unknown proposal diagram: '+id);
  }
  for(const [index,d] of data.entries()) {
    const s=presentation.slides.add();s.background.fill=C.bg;
    if(d.kind==='plan_cover') {
      rect(s,65,79,90,5,C.teal);
      text(s,d.topic,65,103,1100,35,18,C.teal,true);
      text(s,d.title,60,202,1150,105,61,C.navy,true,serif);
      text(s,d.visual,65,330,1120,60,32,C.body);
      rect(s,65,484,5,100,C.teal);
      text(s,d.take,88,477,1060,115,30,C.navy,true);
    } else {
      text(s,d.topic,60,20,1120,25,14,C.teal,true);
      text(s,d.title,56,57,1165,72,d.title.length>54?39:42,C.navy,true,serif);
      rect(s,60,145,1158,2,C.line);
      if(d.kind==='plan_diagram') {
        diagram(s,d.visual);
        d.rows.forEach((r,j)=>{
          const y=179+j*124;
          rect(s,757,y+9,4,57,C.teal);
          text(s,r[0],777,y,435,57,24,C.navy,true);
          text(s,r[1],777,y+61,435,58,21,C.body);
        });
      } else if(d.kind==='plan_questions') {
        d.rows.forEach((r,j)=>{
          const y=190+j*173;
          rect(s,66,y+7,5,119,C.teal);
          text(s,r[0],90,y,1100,60,33,C.navy,true);
          text(s,r[1],90,y+64,1080,60,25,C.body);
        });
      } else if(d.kind==='plan_stages') {
        const w=264,gap=26;
        d.rows.forEach((r,j)=>{
          const x=65+j*(w+gap);
          rect(s,x,250,w,3,C.line);
          rect(s,x,240,5,24,C.teal);
          text(s,r[0],x-6,285,w,90,29,C.navy,true);
          text(s,r[1],x-6,386,w,95,23,C.body);
          if(j<3)arrow(s,x+w-13,224,47);
        });
        caption(s,'PLANNED WORKFLOW',65,186,1050);
      } else if(d.kind==='plan_outcome') {
        d.rows.forEach((r,j)=>{
          const y=176+j*94;
          rect(s,65,y+7,5,60,j<2?C.teal:C.muted);
          text(s,r[0],86,y,1110,39,28,C.navy,true);
          text(s,r[1],86,y+41,1110,37,23,C.body);
        });
      } else throw new Error('Unknown proposal layout: '+d.kind);
      rect(s,60,579,1158,2,C.line);
      text(s,d.take,65,590,1148,65,d.kind==='plan_questions'?23:25,C.teal,true);
    }
    text(s,d.credit||'Research proposal',65,675,1040,23,13,C.muted);
    text(s,String(index+1).padStart(2,'0')+' / '+data.length,1115,675,100,23,14,C.muted,false,font,'right');
    s.speakerNotes.text=d.note+(d.source?'\n\n출처: '+d.source:'');
  }
}
