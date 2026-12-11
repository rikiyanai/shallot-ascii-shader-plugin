/** Completed GPU pages arrive in callback batches. Keep their source order
 * instead of overwriting one completed page with another before the next
 * display tick. This queues existing sealed pages; it creates no frames and
 * does not change simulation time. A bounded three-host-frame presentation
 * age absorbs ordinary completion jitter. Inspection/pause drains immediately. */
export class CompletedFrameQueue<T extends {readonly serial:number;readonly engineFrame:number}> {
 private queued:T[]=[];
 private selected=0;
 private closed=false;
 private completed?:T;
 constructor(private readonly retire:(frame:T)=>void,private readonly age=3,private readonly capacity=6){}
 get size():number{return this.queued.length;}
 /** The newest completed construction controls stillness, independently of
  * which older page is being presented this tick. */
 get latest():T|undefined{return this.completed;}
 discard(test:(frame:T)=>boolean):void{
  this.queued=this.queued.filter(frame=>{if(!test(frame))return true;this.retire(frame);return false;});
  if(this.completed&&test(this.completed))this.completed=undefined;
 }
 push(frame:T):void{
  if(this.closed||frame.serial<=this.selected||this.queued.some(item=>item.serial===frame.serial)){this.retire(frame);return;}
  if(!this.completed||frame.serial>this.completed.serial)this.completed=frame;
  const index=this.queued.findIndex(item=>item.serial>frame.serial);
  if(index<0)this.queued.push(frame);else this.queued.splice(index,0,frame);
  while(this.queued.length>this.capacity)this.retire(this.queued.shift()!);
 }
 take(hostFrame:number,immediate=false):T|undefined{
  if(!this.queued.length)return;
  if(!immediate&&hostFrame-this.queued[0]!.engineFrame<this.age)return;
  if(immediate)while(this.queued.length>1)this.retire(this.queued.shift()!);
  const frame=this.queued.shift()!;this.selected=frame.serial;return frame;
 }
 dispose():void{this.closed=true;for(const frame of this.queued)this.retire(frame);this.queued=[];this.completed=undefined;}
}
