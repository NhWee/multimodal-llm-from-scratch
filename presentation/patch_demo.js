// The demo runs entirely in the browser. Images from the file picker stay local.
(function(){
 const host=document.querySelector('.patch-demo'); if(!host)return;
 const $=name=>host.querySelector('[data-patch="'+name+'"]');
 const original=$('original'), processed=$('processed'), grid=$('grid'), closeup=$('closeup');
 const source=$('source'), mode=$('mode'), size=$('size'), patch=$('patch'), file=$('file');
 let image=new Image(), selection={row:12,col:12}, currentFileUrl=null, layout=null;
 function load(url){image=new Image();image.onload=render;image.onerror=()=>{$('source-info').textContent='Unable to read this image';};image.src=url;}
 function setSource(){if(currentFileUrl){URL.revokeObjectURL(currentFileUrl);currentFileUrl=null}file.value='';load(patchDemoImages[source.value]);}
 function render(){
  if(!image.naturalWidth)return;
  const w=image.naturalWidth,h=image.naturalHeight,T=+size.value,P=+patch.value;
  const oc=original.getContext('2d');const os=Math.min(315/w,200/h);original.width=Math.max(1,Math.round(w*os));original.height=Math.max(1,Math.round(h*os));oc.drawImage(image,0,0,original.width,original.height);
  let width,height,sw,sh,sx,sy,dw,dh;
  if(mode.value==='crop'){
    const scale=T/Math.min(w,h);sw=T/scale;sh=T/scale;sx=(w-sw)/2;sy=(h-sh)/2;width=T;height=T;dw=T;dh=T;
    // Gray the part of the source that the center crop discards.
    oc.fillStyle='rgba(16,42,67,0.58)';oc.fillRect(0,0,original.width,original.height);
    const rx=sx*os,ry=sy*os,rw=sw*os,rh=sh*os;
    oc.drawImage(image,sx,sy,sw,sh,rx,ry,rw,rh);oc.strokeStyle='#f5ca5d';oc.lineWidth=3;oc.strokeRect(rx+1,ry+1,rw-2,rh-2);
  }else{
    const scale=T/Math.max(w,h);dw=Math.max(1,Math.round(w*scale));dh=Math.max(1,Math.round(h*scale));width=Math.ceil(dw/P)*P;height=Math.ceil(dh/P)*P;sw=w;sh=h;sx=sy=0;
  }
  processed.width=width;processed.height=height;const pc=processed.getContext('2d');pc.fillStyle='#cbd6d9';pc.fillRect(0,0,width,height);pc.drawImage(image,sx,sy,sw,sh,0,0,dw,dh);
  // CSS constrains the canvas, so use its displayed dimensions for pointer mapping.
  grid.width=width;grid.height=height;layout={P,width,height,rows:height/P,cols:width/P};
  selection.row=Math.min(selection.row,layout.rows-1);selection.col=Math.min(selection.col,layout.cols-1);
  $('source-info').textContent=w+' × '+h+' px · '+(mode.value==='crop'?'yellow: kept region':'all image content retained');
  $('grid-info').textContent=width+' × '+height+' px · '+layout.cols+' × '+layout.rows+' = '+(layout.cols*layout.rows)+' patches';
  $('mode-info').textContent=mode.value==='crop'?'Center crop discards shaded pixels.':'Aspect ratio preserved; gray pixels pad the grid.';
  selectPatch();
 }
 function selectPatch(){if(!layout)return;const {P,width,height,rows,cols}=layout;const gc=grid.getContext('2d');gc.clearRect(0,0,width,height);gc.strokeStyle='rgba(255,255,255,.85)';gc.lineWidth=Math.max(.65,width/600);gc.beginPath();for(let x=0;x<=width;x+=P){gc.moveTo(x,0);gc.lineTo(x,height)}for(let y=0;y<=height;y+=P){gc.moveTo(0,y);gc.lineTo(width,y)}gc.stroke();gc.strokeStyle='#ffcb48';gc.lineWidth=Math.max(2,width/140);gc.strokeRect(selection.col*P+1,selection.row*P+1,P-2,P-2);
  const c=closeup.getContext('2d');closeup.width=P;closeup.height=P;c.drawImage(processed,selection.col*P,selection.row*P,P,P,0,0,P,P);
  $('patch-info').innerHTML='row '+selection.row+' · col '+selection.col+'<br>sequence index <strong>'+(selection.row*cols+selection.col)+'</strong><br>'+P+' × '+P+' × 3 = <strong>'+(P*P*3)+'</strong><br>RGB values → projection';
 }
 source.addEventListener('change',setSource);[mode,size,patch].forEach(x=>x.addEventListener('change',render));
 file.addEventListener('change',()=>{if(!file.files.length)return;if(currentFileUrl)URL.revokeObjectURL(currentFileUrl);currentFileUrl=URL.createObjectURL(file.files[0]);load(currentFileUrl)});
 processed.addEventListener('click',e=>{if(!layout)return;const rect=processed.getBoundingClientRect();selection.col=Math.max(0,Math.min(layout.cols-1,Math.floor((e.clientX-rect.left)/rect.width*layout.cols)));selection.row=Math.max(0,Math.min(layout.rows-1,Math.floor((e.clientY-rect.top)/rect.height*layout.rows)));selectPatch()});
 processed.parentElement.addEventListener('keydown',e=>{if(!layout)return;const move={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[e.key];if(!move)return;e.preventDefault();e.stopPropagation();selection.row=Math.max(0,Math.min(layout.rows-1,selection.row+move[0]));selection.col=Math.max(0,Math.min(layout.cols-1,selection.col+move[1]));selectPatch()});
 load(patchDemoImages.rocket);
})();
