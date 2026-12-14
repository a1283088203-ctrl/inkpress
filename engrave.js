// Work in a fixed coordinate space so preview and exports share every stroke.
function engrave({w,h,d},[tone,black,detail,density,weight,follow,length,cross,angle]){
 const n=w*h,buf=()=>new Float32Array(n),tmp=buf(),clamp=x=>Math.max(0,Math.min(1,x))
 function blur(src,r,passes=2){
  const dst=buf(),s=1/(2*r+1)
  for(let pass=0;pass<passes;pass++){
   for(let y=0;y<n;y+=w){
    let v=0
    for(let k=-r;k<=r;k++)v+=src[y+Math.min(w-1,Math.max(0,k))]
    for(let x=0;x<w;x++){tmp[y+x]=v*s;v+=src[y+Math.min(w-1,x+r+1)]-src[y+Math.max(0,x-r)]}
   }
   for(let x=0;x<w;x++){
    let v=0
    for(let k=-r;k<=r;k++)v+=tmp[x+Math.min(h-1,Math.max(0,k))*w]
    for(let y=0;y<h;y++){dst[y*w+x]=v*s;v+=tmp[x+Math.min(h-1,y+r+1)*w]-tmp[x+Math.max(0,y-r)*w]}
   }
   src=dst
  }
  return dst
 }
 let raw=buf()
 for(let i=0,j=0;i<n;i++,j+=4)raw[i]=(1-(d[j]*.299+d[j+1]*.587+d[j+2]*.114)/255)*d[j+3]/255
 const fine=blur(raw,1),mid=blur(fine,4),wide=blur(mid,17),u=buf(),v=buf(),shade=buf(),solid=buf()
 const threshold=1.03-black*.0054
 for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++,i++){
  const gx=mid[i+(x<w-1?1:0)]-mid[i-(x?1:0)],gy=mid[i+(y<h-1?w:0)]-mid[i-(y?w:0)]
  u[i]=gy*gy-gx*gx;v[i]=-2*gx*gy
  const a=d[i*4+3]/255,local=(mid[i]-wide[i])*.64,edge=(fine[i]-mid[i])*detail*.045
  shade[i]=clamp((mid[i]*.65+fine[i]*.35+local+(tone-50)*.007)*1.13-.065)*a
  solid[i]=a>.1?Math.max(shade[i]-threshold, (fine[i]+local*.65+edge+(tone-50)*.006)-threshold):-.5
 }
 // Structure tensor in doubled angles avoids sign flips at vertical tangents.
 const U=blur(u,11),V=blur(v,11),dx=buf(),dy=buf()
 const theta=angle*Math.PI/180,ax=Math.cos(2*theta),ay=Math.sin(2*theta)
 for(let i=0;i<n;i++){
  const a=U[i],b=V[i],mag=Math.sqrt(a*a+b*b),t=follow*.01/(mag+.000025)
  const z=.5*Math.atan2(t*b+ay*(1-t*mag),t*a+ax*(1-t*mag))
  dx[i]=Math.cos(z);dy[i]=Math.sin(z)
 }
 // Trace solid shadow boundaries and smooth the half-pixel contours.
 const W=w+1,E=new Uint8Array(W*(h+1)),steps=[1,W,-1,-W],blocks=[]
 for(let i=0;i<n;i++)if(solid[i]>0){
  const j=i+Math.floor(i/w)
  if(!(solid[i-w]>0))E[j]|=1
  if(i%w===w-1||!(solid[i+1]>0))E[j+1]|=2
  if(!(solid[i+w]>0))E[j+W+1]|=4
  if(i%w===0||!(solid[i-1]>0))E[j+W]|=8
 }
 const fmt=x=>Math.round(x*10)/10,pt=p=>fmt(p[0])+' '+fmt(p[1]),avg=(a,b)=>[(a[0]+b[0])/2,(a[1]+b[1])/2]
 function loop(ps){
  let s='M'+pt(avg(ps[ps.length-1],ps[0]))+'Q'
  for(let j=0;j<ps.length;j++)s+=pt(ps[j])+' '+pt(avg(ps[j],ps[(j+1)%ps.length]))+' '
  return s+'Z'
 }
 for(let i=0;i<E.length;i++)while(E[i]){
  let j=i,k=31-Math.clz32(E[j]),ps=[],count=0
  do{
   if(count++%3===0)ps.push([j%W,Math.floor(j/W)])
   E[j]&=~(1<<k);j+=steps[k];k=(k+1)%4
   while(j!==i&&!(E[j]&(1<<k)))k=(k+3)%4
  }while(j!==i)
  if(count>=10)blocks.push(loop(ps))
 }
 let state=49381
 function rnd(){state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296}
 function hatch(second){
  const gap=(13-density*.098)*(second?1.26:1),cut=second?.77-cross*.0038:.194
  const used=new Uint8Array(n),lines=[],stride=Math.max(1.7,Math.min(4,gap*.52)),r=Math.max(2,Math.round(gap*.79)),disc=[]
  for(let y=-r;y<=r;y++)for(let x=-r;x<=r;x++)if(x*x+y*y<=r*r)disc.push(y*w+x)
  const cs=second?.36:1,sn=second?.933:0
  for(let attempt=0;attempt<12*n/(gap*gap);attempt++){
   const seed=Math.floor(rnd()*n)
   if(used[seed]||shade[seed]<cut||solid[seed]>.025)continue
   const limit=Math.ceil((9+length*.81)*(.65+rnd()*.72)/stride)
   function walk(sign){
    let x=seed%w+.5,y=Math.floor(seed/w)+.5,X=0,Y=0,pts=[]
    for(let j=0;j<limit;j++){
     if(x<0||x>=w||y<0||y>=h)break
     let i=Math.floor(y)*w+Math.floor(x)
     if(used[i]||shade[i]<cut-.035||solid[i]>.09)break
     let a=dx[i]*cs-dy[i]*sn,b=dy[i]*cs+dx[i]*sn
     if(j===0?sign<0:X*a+Y*b<0){a=-a;b=-b}
     if(j&&a*X+b*Y<.6)break
     X=.42*X+.58*a;Y=.42*Y+.58*b
     const norm=Math.sqrt(X*X+Y*Y);X/=norm;Y/=norm
     pts.push([x,y,i,sign*X,sign*Y])
     x+=stride*X;y+=stride*Y
    }
    return pts
   }
   let p=walk(-1).reverse().slice(0,-1).concat(walk(1))
   if(p.length<3)continue
   let l=[],right=[],j=0,scale=(.86+rnd()*.28)*(.35+weight*.013)*(second?.68:1)
   for(let [x,y,i,a,b] of p){
    for(let off of disc)used[i+off]=1
    let rad=gap*scale*(.061+.353*clamp((shade[i]-cut)/Math.max(.16,threshold-cut)))*Math.min(1,.22+Math.min(j,p.length-1-j)*.38)
    l.push([x-b*rad,y+a*rad]);right.push([x+b*rad,y-a*rad]);j++
   }
   lines.push(loop(l.concat(right.reverse())))
  }
  return lines
 }
 return {w,h,blocks:blocks.join(''),lines:hatch(false),cross:cross?hatch(true):[]}
}
self.onmessage=({data:{id,source,options}})=>{
 try{self.postMessage({id,result:engrave(source,options)})}catch{self.postMessage({id,error:true})}
}
