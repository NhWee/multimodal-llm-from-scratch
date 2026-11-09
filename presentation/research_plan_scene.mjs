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
    } else if(id==='linear_focus') {
      caption(s,'STATE UPDATE · CONCEPT TO EXPLORE',65,188);
      text(s,'New token',264,242,220,45,25,C.navy,true,font,'center');
      text(s,'↓',349,290,48,45,30,C.teal,false,font,'center');
      node(s,'Past state',65,350,170,92); arrow(s,235,374);
      node(s,'Update',283,350,180,92); arrow(s,463,374);
      node(s,'New state',511,350,190,92);
      text(s,'Fixed-size state during recurrent decoding',65,487,650,60,24,C.body);
    } else throw new Error('Unknown proposal diagram: '+id);
  }
  for(const [index,d] of data.entries()) {
    const s=presentation.slides.add();s.background.fill=C.bg;
    if(d.kind==='plan_cover') {
      rect(s,65,79,90,5,C.teal);
      text(s,d.topic,65,103,1100,35,18,C.teal,true);
      text(s,d.title,60,202,1150,105,61,C.navy,true,serif);
      text(s,d.visual,65,330,1120,60,32,C.body);
      if(d.take) {
        rect(s,65,484,5,100,C.teal);
        text(s,d.take,88,477,1060,115,30,C.navy,true);
      }
    } else {
      text(s,d.topic,60,20,1120,25,14,C.teal,true);
      text(s,d.title,56,57,1165,72,d.title.length>54?39:42,C.navy,true,serif);
      rect(s,60,145,1158,2,C.line);
      if(d.kind==='plan_motivation') {
        diagram(s,d.visual);
        d.rows.forEach((r,j)=>{
          const y=221+j*172;
          rect(s,757,y+9,4,82,C.teal);
          text(s,r[0],777,y,435,102,32,C.navy,true);
        });
      } else if(d.kind==='plan_diagram') {
        diagram(s,d.visual);
        caption(s,'TO EXPLORE',777,188,435);
        d.rows.forEach((r,j)=>{
          const y=246+j*113;
          rect(s,757,y+9,4,57,C.teal);
          text(s,r[0],777,y,435,57,24,C.navy,true);
          text(s,r[1],777,y+61,435,58,21,C.body);
        });
      } else if(d.kind==='plan_questions') {
        d.rows.forEach((r,j)=>{
          const y=196+j*217;
          rect(s,66,y+7,5,150,C.teal);
          text(s,r[0],90,y,1100,60,33,C.navy,true);
          text(s,r[1],90,y+64,1080,48,27,C.body);
          if(r[2])text(s,r[2],90,y+115,1080,36,21,C.muted);
        });
      } else if(d.kind==='plan_examples') {
        d.rows.forEach((r,j)=>{
          const y=186+j*190;
          rect(s,65,y+9,4,105,C.teal);
          text(s,r[0],85,y,295,52,32,C.navy,true);
          text(s,r[1],85,y+58,270,68,22,C.body);
          text(s,r[2],85,y+133,1070,33,19,C.muted,false,'IBM Plex Mono');
          if(j===0) {
            node(s,'Token',397,y+15,145,80); arrow(s,542,y+33);
            node(s,'SSM state',590,y+15,205,80); arrow(s,795,y+33);
            node(s,'Output',843,y+15,160,80);
            text(s,'State update',1031,y+7,180,90,25,C.navy,true);
          } else {
            node(s,'Gated\nDeltaNet',397,y+15,230,80); arrow(s,627,y+33);
            node(s,'Gated\nattention',675,y+15,230,80);
            text(s,'Hybrid layers',946,y+7,265,90,25,C.navy,true);
          }
        });
      } else if(d.kind==='plan_summary') {
        d.rows.forEach((r,j)=>{
          const y=205+j*137;
          rect(s,65,y+7,5,79,C.teal);
          text(s,r[0],86,y,1110,45,32,C.navy,true);
          text(s,r[1],86,y+50,1110,45,27,C.body);
        });
      } else throw new Error('Unknown proposal layout: '+d.kind);
      if(d.take) {
        rect(s,60,579,1158,2,C.line);
        text(s,d.take,65,590,1148,65,25,C.teal,true);
      }
    }
    text(s,d.credit||'Research proposal',65,675,1040,23,13,C.muted);
    text(s,String(index+1).padStart(2,'0')+' / '+data.length,1115,675,100,23,14,C.muted,false,font,'right');
    s.speakerNotes.text=d.note+(d.source?'\n\n출처: '+d.source:'');
  }
}
