import fs from 'node:fs/promises';
import path from 'node:path';

// Editable diagrams for the image/video research introduction.
export async function buildEmbeddingScene(root,data,presentation) {
  const C={bg:'#F7FAFC',navy:'#102A43',body:'#344E5C',muted:'#587183',teal:'#007D82',line:'#B3CED3',light:'#E8F2F5',mid:'#C4E2E4',white:'#FFFFFF',gray:'#E4EAEE'};
  const font='IBM Plex Sans',serif='Source Serif 4';
  function rect(s,x,y,w,h,fill,stroke='none',width=0) {
    s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:stroke,width}});
  }
  function text(s,value,x,y,w,h,size=24,color=C.navy,bold=false,f=font,align='left') {
    const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
    a.text=value;a.text.style={typeface:f,fontSize:size,color,bold,alignment:align,verticalAlignment:'middle',wrap:true};
  }
  function node(s,label,x,y,w,h=80,fill=C.white,size=24) {
    rect(s,x,y,w,h,fill,C.line,1);text(s,label,x+6,y+3,w-12,h-6,size,C.navy,true,font,'center');
  }
  function arrow(s,x,y,w=44) {text(s,'→',x,y,w,42,29,C.teal,false,font,'center')}
  function caption(s,t,x,y,w=650) {text(s,t,x,y,w,30,16,C.muted,true)}
  function vector(s,x,y,w=86,h=30) {
    for(let k=0;k<4;k++)rect(s,x+k*w/4,y,w/4-3,h,k%2?C.mid:C.light,C.line,1);
  }
  async function diagram(s,id) {
    if(id==='input_bridge') {
      caption(s,'BOOK FOUNDATION',65,190);
      node(s,'Text token IDs',65,238,215);arrow(s,280,256);node(s,'Embedding',324,238,190);arrow(s,514,256);node(s,'LLM\ninput',558,238,150);
      caption(s,'PATH TO EXPLORE',65,372);
      node(s,'Images / video',65,420,215);arrow(s,280,438);node(s,'Visual features',324,420,190);arrow(s,514,438);node(s,'LLM\ninput',558,420,150);
    } else if(id==='image_patches') {
      caption(s,'IMAGE REGIONS',65,190,260);
      const bytes=await fs.readFile(path.join(root,'presentation/assets/photos/astronaut.png'));
      s.images.add({blob:new Uint8Array(bytes),contentType:'image/png',position:{left:70,top:252,width:220,height:220},fit:'contain',alt:'NASA astronaut Eileen Collins with an illustrative 4 by 4 patch grid'});
      for(let i=1;i<4;i++) {
        rect(s,70+i*55-1,252,2,220,C.white);
        rect(s,70,252+i*55-1,220,2,C.white);
      }
      rect(s,180,307,55,55,'none',C.teal,4);
      arrow(s,303,338);
      node(s,'Shared\nprojection',360,312,175,100,C.white,24);
      arrow(s,545,338);
      caption(s,'VECTORS',594,252,132);
      for(const [number,y] of [[1,302],[2,350],[16,446]]) {
        text(s,String(number),699,y-2,38,32,18,C.muted);
        vector(s,602,y,92,29);
      }
      text(s,'⋮',620,392,50,40,30,C.muted,false,font,'center');
      text(s,'Illustrative patch grid',65,498,275,42,21,C.body);
      text(s,'One vector per patch',352,498,358,42,21,C.body);
    } else if(id==='vision_language') {
      caption(s,'IMAGE FEATURE PATH',65,190);
      node(s,'Patch\nembeddings',65,248,175,94);arrow(s,240,274);
      node(s,'Vision\nblocks',284,248,190,94);arrow(s,474,274);
      node(s,'Projector',518,248,188,94);
      caption(s,'ONE LLM INPUT SEQUENCE',65,392);
      const labels=['V1','V2','V3','V4','T1','T2','T3'];
      labels.forEach((label,i)=>node(s,label,65+i*92,441,84,59,i<4?C.mid:C.gray,20));
      text(s,'visual vectors',65,513,330,40,22,C.teal,true);
      text(s,'text embeddings',430,513,280,40,22,C.body);
    } else if(id==='video_frames') {
      caption(s,'SAMPLED FRAMES · CONCEPTUAL',65,190);
      for(let i=0;i<3;i++) {
        const x=70+i*220;
        node(s,'Frame '+(i+1),x,247,180,70,C.white,25);
        text(s,['earlier','middle','later'][i],x,325,180,34,20,C.muted,false,font,'center');
        if(i<2)arrow(s,x+180,260,42);
        text(s,'↓',x+69,366,42,42,28,C.teal,false,font,'center');
        for(let j=0;j<4;j++)rect(s,x+j*43,428,36,52,i===1?C.mid:C.light,C.line,1);
      }
      text(s,'Spatial position + temporal position',65,510,650,48,24,C.navy,true);
    } else throw Error('Unknown embedding diagram: '+id);
  }
  for(const [i,d] of data.entries()) {
    const s=presentation.slides.add();s.background.fill=C.bg;
    if(d.kind==='embedding_cover') {
      rect(s,65,79,90,5,C.teal);
      text(s,d.topic,65,103,1100,35,18,C.teal,true);
      text(s,d.title,60,205,1150,106,59,C.navy,true,serif);
      text(s,d.visual,65,333,1120,60,32,C.body);
    } else {
      text(s,d.topic,60,20,1120,25,14,C.teal,true);
      text(s,d.title,56,57,1165,72,42,C.navy,true,serif);
      rect(s,60,145,1158,2,C.line);
      if(d.kind==='embedding_diagram') {
        await diagram(s,d.visual);
        caption(s,'TO EXPLORE',775,190,435);
        d.rows.forEach((r,j)=>{
          const y=245+j*115;
          rect(s,754,y+8,4,62,C.teal);
          text(s,r[0],775,y,435,53,26,C.navy,true);
          text(s,r[1],775,y+58,435,60,23,C.body);
        });
      } else if(d.kind==='embedding_cases') {
        d.rows.forEach((r,j)=>{
          const y=189+j*164;
          rect(s,65,y+9,4,112,C.teal);
          text(s,r[0],85,y,275,58,34,C.navy,true);
          text(s,r[1],380,y,820,58,29,C.navy,true);
          text(s,r[2],380,y+67,820,51,24,C.body);
        });
        caption(s,'EXISTING CODE TO TRY',65,523,300);
        text(s,'patchify_real.py  ·  video_tokens.py',376,519,830,42,23,C.body,false,'IBM Plex Mono');
      } else if(d.kind==='embedding_summary') {
        d.rows.forEach((r,j)=>{
          const y=203+j*137;
          rect(s,65,y+7,5,79,C.teal);
          text(s,r[0],86,y,1110,45,32,C.navy,true);
          text(s,r[1],86,y+50,1110,45,27,C.body);
        });
      } else throw Error('Unknown embedding layout: '+d.kind);
      if(d.take) {
        rect(s,60,585,1158,2,C.line);
        text(s,d.take,65,596,1148,58,25,C.teal,true);
      }
    }
    text(s,d.credit,65,675,1040,23,13,C.muted);
    text(s,String(i+1).padStart(2,'0')+' / '+data.length,1115,675,100,23,14,C.muted,false,font,'right');
    s.speakerNotes.text=d.note+(d.source?'\n\n출처: '+d.source:'');
  }
}
