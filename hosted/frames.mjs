// Original demo designs. The GPU application uses the private catalogue instead.
const shapes = {
  Square: "M15 -10 Q17 -37 46 -39 Q92 -44 136 -35 Q147 -32 144 -17 L136 30 Q130 59 100 60 L66 59 Q36 59 27 30 Z",
  Round: "M17 -5 C22 -54 119 -64 140 -14 C156 32 114 74 74 64 C42 59 19 34 17 -5 Z",
  Oval: "M15 -5 C17 -45 123 -50 143 -18 C157 24 118 51 77 51 C37 51 17 29 15 -5 Z",
  Wing: "M15 -5 C18 -40 95 -32 148 -52 Q150 -20 134 20 Q123 58 80 57 Q24 56 15 -5 Z",
  Pilot: "M14 2 C23 -45 42 -40 74 -40 Q130 -42 140 -11 C163 65 108 83 63 58 Q6 27 14 2 Z",
  Slim: "M15 -8 Q15 -29 43 -29 Q94 -31 136 -26 Q147 -26 145 -11 L140 21 Q137 42 115 42 L46 42 Q25 41 22 23 Z"
};
export const designs = [
  ["Atlas","Square","Black ink",136,10,"#100f13","#414143"],
  ["Alba","Round","Antique gold",132,4,"#74471e","#d6ad67"],
  ["Sage","Wing","Forest",138,9,"#102d26","#447468"],
  ["Breeze","Pilot","Tea gradient",140,4,"#573825","#af8151","#71422d"],
  ["Aster","Slim","Oxblood",135,9,"#431922","#853849"],
  ["Solis","Round","Amber",133,9,"#774114","#cd904b"],
  ["Noir","Wing","Black smoke",139,11,"#0f1213","#39373c","#342f3c"],
  ["Reed","Oval","Brushed steel",130,4,"#373e45","#9ba9b3"],
  ["Cove","Square","Marine",141,7,"#112439","#2f5769"],
  ["Vale","Pilot","Graphite",137,4,"#22201f","#666467"]
].map(([name,shape,finish,mm,gauge,ink,light,tint])=>({name,shape,finish,mm,gauge,ink,light,tint}));

const clamp = (v,min,max)=>Math.min(max,Math.max(min,v));
// Scale z in the same units as x. A face turned towards image right
// exposes its nearer hinge on the left edge of the image.
export function placement(canvas, points, mm) {
  const {width:w,height:h} = canvas;
  if (!points) return {x:w/2, y:h*.47, roll:0, skew:0, compression:1, scale:w/390};
  const xy = i => [points[i].x*w,points[i].y*h];
  const [lx,ly] = xy(468), [rx,ry] = xy(473);
  const span = Math.hypot(rx-lx,ry-ly);
  const breadth = Math.hypot(...xy(454).map((v,i)=>v-xy(234)[i]));
  const depth=(points[454].z-points[234].z)*w;
  const yaw=Math.atan2(depth,breadth);
  const skew=-Math.sin(yaw);
  const compression=Math.max(.42,Math.cos(yaw));
  const faceWidth=Math.hypot(breadth,depth);
  const opticalWidth=clamp(span/compression*mm/63,faceWidth*.91,faceWidth*1.15);
  // Change the apparent width on a turn while preserving the lens height.
  const scale=(opticalWidth+(faceWidth*mm/136-opticalWidth)*skew**2)/300;
  const roll=clamp(Math.atan2(ry-ly,rx-lx),-.42,.42);
  const [noseX,noseY] = xy(6);
  // Keep the bridge on the nasal midline but measure lens height from the
  // eye line. The nose landmark projects lower as the head pitches down.
  const c=Math.cos(roll),s=Math.sin(roll);
  const belowEyes=(noseY-(ly+ry)/2)*c-(noseX-(lx+rx)/2)*s;
  const lift=clamp(belowEyes,-14*scale,24*scale);
  const x=noseX+s*lift, y=noseY-c*lift;
  // The mesh ends on the temple, just short of the ear. Estimate a short
  // extension along the local horizontal and feather its hidden end.
  const [tx,ty]=xy(skew>0?356:127);
  const reach=skew*faceWidth*.135;
  return {x,y,roll,scale,skew,compression,yaw:yaw*180/Math.PI,
          ear:[tx+c*reach,ty+s*reach]};
}

export function drawFrame(canvas, frame, points) {
  const ctx = canvas.getContext("2d");
  const {shape,ink,light,tint,gauge,mm} = frame;
  const {x,y,scale,skew,roll,ear,compression} = placement(canvas,points,mm);
  ctx.save();
  if (!points) {
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.save();
    ctx.translate(x,y+scale*83);
    ctx.scale(1,.06);
    const shade = ctx.createRadialGradient(0,0,0,0,0,scale*157);
    shade.addColorStop(0,"#23211a47");
    shade.addColorStop(1,"#23211a00");
    ctx.fillStyle = shade;
    ctx.fillRect(-170*scale,-170*scale,340*scale,340*scale);
    ctx.restore();
  }
  ctx.translate(x,y);
  ctx.rotate(roll);
  ctx.scale(scale,scale);
  ctx.lineJoin="round";
  ctx.lineCap="round";
  const stroke = (path,color,size) => {
    ctx.strokeStyle=color;
    ctx.lineWidth=size;
    ctx.stroke(typeof path==="string"?new Path2D(path):path);
  };
  const material = ctx.createLinearGradient(0,-48,0,66);
  for (const [offset,color] of [[0,ink],[.1,light],[.22,ink],[.65,ink],[.92,light],[1,ink]]) material.addColorStop(offset,color);
  const bridge = shape==="Pilot"?"M-19 -13 Q0 -25 19 -13 M-39 -36 Q0 -30 39 -36":"M-17 -9 Q0 -22 17 -9";
  ctx.save();
  ctx.scale(compression,1);
  stroke(bridge,material,gauge);
  ctx.restore();
  const rim = new Path2D(shapes[shape]);
  for (const side of [-1,1]) {
    ctx.save();
    const width=compression*(1+side*skew*.23);
    ctx.scale(side*width,1);
    const hingeY=shape==="Slim"?-16:-23;
    const hingeX={Round:134, Oval:139, Wing:142, Pilot:134, Slim:141, Square:143}[shape];
    if (ear && side*skew>.16) {
      const dx=ear[0]-x,dy=ear[1]-y;
      const endX=side*(dx*Math.cos(roll)+dy*Math.sin(roll))/scale/width;
      const endY=(-dx*Math.sin(roll)+dy*Math.cos(roll))/scale;
      if (endX>hingeX+1) {
        const arm=ctx.createLinearGradient(hingeX,hingeY,endX,endY);
        arm.addColorStop(0,ink);
        arm.addColorStop(.68,ink);
        arm.addColorStop(.87,ink+"cd");
        arm.addColorStop(1,ink+"00");
        stroke("M"+hingeX+" "+hingeY+" L"+endX+" "+endY,arm,gauge*.87);
      }
    }
    const glass = ctx.createLinearGradient(60,-30,85,67);
    glass.addColorStop(0,tint?tint+"ed":"#dae6f01f");
    glass.addColorStop(.48,tint?tint+"c0":"#a8b6bc0b");
    glass.addColorStop(1,tint?tint+"83":"#b3bfca12");
    ctx.fillStyle=glass;
    ctx.fill(rim);
    ctx.shadowColor="#110d0a55";
    ctx.shadowBlur=scale*4;
    ctx.shadowOffsetY=scale*4;
    stroke(rim,ink,gauge);
    ctx.shadowColor="transparent";
    stroke(rim,material,gauge*.82);
    stroke("M"+hingeX+" "+hingeY+" h8",ink,gauge*1.09);
    stroke("M"+(hingeX+2)+" "+hingeY+" h4","#ded4b9",1.65);
    ctx.save();
    ctx.clip(rim);
    stroke("M38 53 L91 -52",points?"#ffffff08":"#ffffff4d",15);
    stroke("M52 54 L105 -51",points?"#ffffff07":"#ffffff4d",5);
    ctx.restore();
    ctx.restore();
  }
  ctx.restore();
}
