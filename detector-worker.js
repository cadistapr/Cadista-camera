/* Balón Track IA v2.7 — inferencia aislada del hilo de interfaz */
importScripts('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js');
importScripts('https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js');
let model=null, busy=false, lastPoint=null, lastGlobal=0;
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
async function init(){
  try{
    // WebGL en worker cuando el navegador lo permite; fallback CPU.
    try{await tf.setBackend('webgl');}catch(_){try{await tf.setBackend('cpu');}catch(__){}}
    await tf.ready();
    model=await cocoSsd.load({base:'lite_mobilenet_v2'});
    const warm=new OffscreenCanvas(320,320);
    const warmCtx=warm.getContext('2d');
    await model.detect(warmCtx.getImageData(0,0,320,320),1,.01);
    postMessage({type:'ready',backend:tf.getBackend()});
  }catch(e){postMessage({type:'error',message:'no se pudo cargar el modelo: '+(e.message||e)});}
}
async function detectBitmap(bitmap){
  if(busy||!model){bitmap.close();return;}
  busy=true;const start=performance.now();
  try{
    const w=bitmap.width,h=bitmap.height,now=performance.now();
    const full=!lastPoint||now-lastGlobal>1400;
    let sx=0,sy=0,sw=w,sh=h,size=512;
    if(!full){
      // Ventana amplia alrededor de la última posición; evita procesar todo el campo en cada pasada.
      sw=w*.58;sh=h*.58;
      sx=clamp(lastPoint.x*w-sw/2,0,w-sw);sy=clamp(lastPoint.y*h-sh/2,0,h-sh);size=352;
    }else lastGlobal=now;
    const outH=Math.max(240,Math.round(size*sh/sw));
    const canvas=new OffscreenCanvas(size,outH),ctx=canvas.getContext('2d');
    ctx.drawImage(bitmap,sx,sy,sw,sh,0,0,size,outH);
    const imageData=ctx.getImageData(0,0,size,outH);
    const preds=await model.detect(imageData,18,.065);
    const balls=preds.filter(p=>p.class==='sports ball'&&p.score>.075);
    let best=null,bestScore=-1;
    for(const p of balls){
      const [x,y,bw,bh]=p.bbox;
      const nx=clamp((sx+(x+bw/2)*sw/size)/w,0,1);
      const ny=clamp((sy+(y+bh/2)*sh/outH)/h,0,1);
      const area=(bw*sw/size)*(bh*sh/outH)/(w*h);
      const distance=lastPoint?Math.hypot(nx-lastPoint.x,ny-lastPoint.y):0;
      const continuity=lastPoint?Math.exp(-distance*5):1;
      const score=p.score*(lastPoint ? (.55+.45*continuity) : 1)+clamp(Math.sqrt(area)*2.5,0,.15);
      if(score>bestScore){bestScore=score;best={x:nx,y:ny,score:p.score,area};}
    }
    if(best)lastPoint={x:best.x,y:best.y};
    else if(full)lastPoint=null;
    postMessage({type:'result',point:best,elapsed:performance.now()-start});
  }catch(e){postMessage({type:'error',message:e.message||'fallo de inferencia'});}
  finally{bitmap.close();busy=false;}
}
onmessage=e=>{
  const d=e.data||{};
  if(d.type==='frame'&&d.bitmap)detectBitmap(d.bitmap);
  else if(d.type==='reset'){lastPoint=null;lastGlobal=0;}
};
init();
