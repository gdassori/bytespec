//! Lower the fixed serial and triple schedules before entering the timed path.
use super::{engine::Command, gguf::Directory, target::Target, GROUP, WINDOW};
use std::io;

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "unexpected Intel command schedule")
}

// Pack FP16 keys and values into the FP32 key span of `rows` positions.
fn compact(c: &mut Command, prev: Option<&Command>, rows: u32) -> io::Result<()> {
    let span = rows * 512;
    if c.op == 11 {
        if c.params[7] != c.params[6] + span { return Err(bad()); }
        c.params[7] = c.params[6] + span / 2;
        c.params[14] = 1;
    } else {
        let prev = prev.ok_or_else(bad)?;
        if prev.op != 11 || c.params[2] != prev.params[6] || c.params[3] != c.params[2] + span {
            return Err(bad());
        }
        c.params[3] = prev.params[7];
        c.params[8] = 1;
    }
    Ok(())
}

fn fuse(ops: &[Command], names: &[String], dir: &Directory, layer: u32,
        batch: u32, out: &mut Vec<Command>) -> io::Result<usize> {
    let step = if ops.get(1).ok_or_else(bad)?.op == 4 { 2 } else { 1 };
    let end = 1 + 4 * step;
    let activation = ops.get(end).ok_or_else(bad)?;
    let route = &ops[0].params;
    if activation.op != 6 || activation.params[3..5] != [512,512] || route[3..5]!=[256,8] {
        return Err(bad());
    }
    let mut depth = [0;4];
    let mut mats = [Command::default();4];
    for (i, suffix) in ["gate_exps","gate_exps_hi","up_exps","up_exps_hi"].iter().enumerate() {
        let mat = ops[(i+1)*step];
        let name = names.get(mat.weight as usize).ok_or_else(bad)?;
        let t = dir.tensors.get(name).ok_or_else(bad)?;
        let kind = if i%2==0 {67} else {64};
        if mat.op!=16 || *name!=format!("blk.{layer}.ffn_{suffix}.weight")
            || mat.params[1..6]!=[activation.params[i/2],2048,512,batch,kind]
            || mat.params[7..9]!=[8,route[1]] || t.kind!=kind || t.shape.len()!=3
            || t.shape[2]>=256 || mat.params[10]!=0 { return Err(bad()); }
        if step==2 {
            let h = ops[(i+1)*2-1];
            if h.op!=4 || h.params[1]!=mat.params[0] || h.params[0]!=ops[1].params[0]
                || h.params[2..]!=ops[1].params[2..] { return Err(bad()); }
        } else if i>0 && mat.params[0]!=mats[0].params[0] { return Err(bad()); }
        depth[i]=t.shape[2] as u32;
        mats[i]=mat;
    }
    if depth[..2]!=depth[2..] || depth[0]+depth[1]!=256 { return Err(bad()); }
    if batch!=1 {
        let mut group = Command {op:93,x:1,y:1,z:1,..Command::default()};
        group.params[..3].copy_from_slice(&[route[1],layer,8*batch]);
        out.push(group);
    }
    if step==2 { out.push(ops[end-2]); }
    let mut cmd=mats[0];
    cmd.op=89;
    cmd.params[0]=mats[3].params[0];
    cmd.params[11..20].copy_from_slice(&[depth[0],256,mats[1].params[9],mats[1].params[6],
        depth[1],activation.params[1],mats[1].weight,mats[2].weight,mats[3].weight]);
    out.push(cmd);
    Ok(end)
}

fn siblings(ops: &[Command], names: &[String], out: &mut Vec<Command>) -> usize {
    if ops.len()<4 || ops[0].op!=4 { return 0; }
    let Some(name)=names.get(ops[1].weight as usize) else { return 0; };
    let Some((layer,_))=name.strip_suffix(".weight").and_then(|s| s.rsplit_once('.')) else {return 0;};
    let groups: &[&[(&str,u32)]] = &[
        &[("ffn_gate_shexp",512),("ffn_up_shexp",512)],
        &[("attn_qkv_gate",12288),("ssm_beta_alpha",64)],
        &[("ple_key",8192),("ple_value",2048)],
        &[("attn_q",8192),("attn_k",512),("attn_v",512)],
        &[("attn_q",8192),("attn_k",512)], &[("attn_k",512),("attn_v",512)],
    ];
    let p=ops[0].params;
    if p[2]!=2048 || p[3]==0 || p[3]>2048 || p[5..7]!=[0,0] {return 0;}
    'group: for group in groups {
        let count=group.len()*2;
        if ops.len()<count {continue;}
        let high=ops[1].params[1]+3*group[0].1;
        let mut cursor=high;
        for (i,(stem,rows)) in group.iter().enumerate() {
            let (h,m)=(ops[i*2],ops[i*2+1]);
            let Some(next)=cursor.checked_sub(3*rows) else {continue 'group;};
            cursor=next;
            if cursor<6144 || h.op!=4 || h.params[..7]!=[p[0],cursor-6144,2048,p[3],p[4],0,0]
                || m.op!=16 || m.params[..11]!=[cursor-6144,cursor,2048,*rows,3,66,1280,0,0,0,0]
                || names.get(m.weight as usize)!=Some(&format!("{layer}.{stem}.weight"))
            {continue 'group;}
        }
        if (p[0]<high && p[0]+6144>cursor-6144) ||
            (p[4]!=0 && p[4]<high && p[4]+2048>cursor-6144) {continue;}
        out.push(ops[count-2]);
        // Recorder-only metadata in slot 31. The first projection keeps
        // its producer barrier. Later outputs are disjoint by construction.
        let tag = if group[0].0 == "ffn_gate_shexp" { 1 } else { 2 };
        for (index, mut m) in ops[1..count].iter().step_by(2).copied().enumerate() {
            m.params[31] = if index == 0 { 0 } else { tag };
            m.params[0]=cursor-6144;
            out.push(m);
        }
        return count;
    }
    0
}

impl Target {
    pub fn schedule(&self, dir: &Directory, batch:u32, scale:f32) -> io::Result<Vec<Command>> {
        // A wide window has its own rows and no output head.
        // So has a group, which is lowered like a window.
        let group=batch as usize==GROUP && !self.group.is_empty();
        let window=group || (batch as usize==WINDOW && !self.wide.is_empty());
        let ops=match batch {
            1=>&self.serial,3=>&self.triple,_ if group=>&self.group,_ if window=>&self.wide,_=>return Err(bad())
        };
        let (hidden,lookup)=if group {(self.group_hidden,self.group_lookup)}
            else if window {(self.wide_hidden,self.wide_lookup)} else {(self.hidden,self.lookup)};
        let mut first=Command {op:17,x:16,y:batch,z:1,..Command::default()};
        first.params[..3].copy_from_slice(&[hidden,lookup,scale.to_bits()]);
        let mut out=vec![first];
        let (mut i,mut layer,mut pairs,mut saved)=(0,0,0,0);
        while i<ops.len() {
            let mut c=ops[i];
            if batch==3 && c.op==4 {
                let n=siblings(&ops[i..],&self.weights,&mut out);
                if n!=0 {saved+=n/2-1; i+=n; continue;}
            }
            match c.op {
                5=>{
                    out.push(c);
                    i+=fuse(&ops[i..],&self.weights,dir,layer,batch,&mut out)?;
                    layer+=1;
                    continue;
                }
                11=>compact(&mut c,None,self.capacity)?,
                12=>{
                    compact(&mut c,out.last(),self.capacity)?;
                    pairs+=1;
                }
                16 if batch==1 && c.params[5]==66 && c.params[7..11]==[0;4]=>{
                    let name=self.weights.get(c.weight as usize).ok_or_else(bad)?;
                    if matches!(c.params[2],256|512|2048|4096|8192) && (name.starts_with("output_hc_")
                        || [".hc_",".attn_",".ssm_","_shexp."].iter().any(|s| name.contains(s))) {
                        c.op=if matches!(c.params[2],2048|8192) && c.params[3]<=512 {91} else {90};
                    }
                }
                _=>{}
            }
            out.push(c);
            i+=1;
        }
        // Classify only named B3 projections. Attention K/V have the
        // same dimensions as shared gate/up and must remain separate.
        if batch == 3 {
            for m in out.iter_mut().filter(|m| m.op == 16 && m.params[5] == 66) {
                let name = self.weights.get(m.weight as usize).ok_or_else(bad)?;
                m.params[30] = match name.rsplit('.').nth(1) {
                    Some("ffn_gate_shexp" | "ffn_up_shexp" | "ffn_down_shexp") => 1,
                    Some("ssm_out") => 2,
                    _ => 0,
                };
            }
        }
        if window && cfg!(verify8) {
            if layer!=40 || pairs!=10 || out.last().map(|c| c.op)!=Some(15) { return Err(bad()); }
            let mut last=Command {op:18,x:1,y:batch,z:1,..Command::default()};
            last.params[0]=self.winners;
            out.push(last);
            return Ok(out);
        }
        if window {
            let injections=out.iter().filter(|c| c.op==3).count();
            if layer!=40 || pairs!=10 || injections!=80 || out.last().map(|c| c.op)!=Some(3) { return Err(bad()); }
            return Ok(out);
        }
        let mut last=Command {op:18,x:1,y:batch,z:1,..Command::default()};
        last.params[0]=self.winners;
        out.push(last);
        if layer!=40 || pairs!=10 || saved>91 || out.len()+saved!=if batch==3 {1625} else {1585} {
            return Err(bad());
        }
        Ok(out)
    }
}

/// Count the commands before the output head of a lowered B3 program. The
/// head is everything after the last injection into the hidden state: the
/// output mixer, both vocabulary projections and the winner selection. Any
/// other layout, name or operand fails, so nothing else can be skipped.
pub(crate) fn head(program: &[Command], weights: &[&str]) -> io::Result<usize> {
    let keep = program.iter().rposition(|c| c.op==3).ok_or_else(bad)?+1;
    let (body, tail) = program.split_at(keep);
    let name = |c: &Command| weights.get(c.weight as usize).copied().unwrap_or("");
    if body[0].op!=17 || body.iter().filter(|c| c.op==3).count()!=80
        || body.iter().any(|c| matches!(c.op,16|89) && !name(c).starts_with("blk.")) { return Err(bad()); }
    let hidden = body[0].params[0];
    // Fold each transform into the mixer projection right after it.
    let mut ops = tail.to_vec();
    for i in 0..ops.len() {
        if ops[i].op!=4 { continue; }
        let input = ops[i].params;
        let next = ops.get_mut(i+1).ok_or_else(bad)?;
        if next.op!=16 || !name(next).starts_with("output_hc_") || next.params[0]!=input[1] { return Err(bad()); }
        next.params[0] = input[0];
    }
    ops.retain(|c| c.op!=4);
    let &[norm,down,mix,up,reduce,hi,lo,select,last] = ops.as_slice() else { return Err(bad()); };
    if ops.iter().map(|c| c.op).ne([0,16,1,16,2,16,16,15,18]) || ops.iter().any(|c| c.y!=if c.op==16 {1} else {3})
        || [&down,&up,&hi,&lo].map(name)!=["output_hc_down.weight","output_hc_up.weight","output_hi.weight","output_lo.weight"]
    { return Err(bad()); }
    if norm.params[0]!=hidden || down.params[0]!=norm.params[1] || mix.params[0]!=down.params[1]
        || up.params[0]!=mix.params[1] || reduce.params[..2]!=[norm.params[1],up.params[1]]
        || [hi,lo].iter().any(|m| m.params[0]!=reduce.params[2])
        || select.params[..2]!=[hi.params[1],lo.params[1]] || select.params[3]!=last.params[0] { return Err(bad()); }
    Ok(keep)
}

#[test]
fn shared_transform_and_tier_indices() -> io::Result<()> {
    use super::gguf::Tensor;
    let mut ops = [Command::default(); 6];
    let mut dir=Directory { tensors:Default::default(),metadata:Default::default(),base:0 };
    ops[0].op=5;
    ops[0].params[1..5].copy_from_slice(&[32,48,256,8]);
    ops[5].op=6;
    ops[5].params[..5].copy_from_slice(&[300,500,900,512,512]);
    let mut names=Vec::new();
    for (i,s) in ["gate_exps","gate_exps_hi","up_exps","up_exps_hi"].iter().enumerate() {
        let name=format!("blk.0.ffn_{s}.weight");
        let kind=if i%2==0 {67} else {64};
        dir.tensors.insert(name.clone(),Tensor {shape:vec![2048,512,128],kind,bytes:0,offset:0});
        names.push(name);
        let m=&mut ops[i+1];
        m.op=16;
        m.weight=i as u32;
        m.params[..11].copy_from_slice(&[20,if i<2 {300} else {500},2048,512,3,kind,432,8,32,42,0]);
    }
    let mut result=vec![];
    assert_eq!(fuse(&ops,&names,&dir,0,3,&mut result)?,5);
    assert_eq!(result[0].op,93);
    assert_eq!(&result[1].params[16..20],&[500,1,2,3]);
    ops[2].params[0]+=1;
    assert!(fuse(&ops,&names,&dir,0,3,&mut result).is_err());
    let names=vec!["blk.0.ffn_gate_shexp.weight".into(),"blk.0.ffn_up_shexp.weight".into()];
    let mut block=[Command::default();4];
    for i in 0..2 {
        let dst=50000-i as u32*1536;
        block[2*i].op=4;
        block[2*i].params[..5].copy_from_slice(&[60000,dst-6144,2048,128,0]);
        block[2*i+1].op=16;
        block[2*i+1].weight=i as u32;
        block[2*i+1].params[..7].copy_from_slice(&[dst-6144,dst,2048,512,3,66,1280]);
    }
    result.clear();
    assert_eq!(siblings(&block,&names,&mut result),4);
    assert_eq!(result.len(),3);
    assert_eq!(result[1].params[0],result[2].params[0]);
    assert_eq!((result[1].params[31], result[2].params[31]), (0, 1));
    let kv = vec!["blk.0.attn_k.weight".into(), "blk.0.attn_v.weight".into()];
    result.clear();
    assert_eq!(siblings(&block,&kv,&mut result),4);
    assert_eq!((result[1].params[31], result[2].params[31]), (0, 2));
    result.clear();
    block[3].params[1] += 1;
    assert_eq!(siblings(&block,&names,&mut result),0);
    assert!(result.is_empty());
    // FP16 K/V offsets follow the context capacity. TG64 keeps 33280/16640.
    for (rows,full,half) in [(65,33280,16640),(1280,655360,327680)] {
        let mut rotate=Command {op:11,..Command::default()};
        rotate.params[6..8].copy_from_slice(&[900,900+full]);
        let mut attend=Command {op:12,..Command::default()};
        attend.params[2..4].copy_from_slice(&[900,900+full]);
        compact(&mut rotate,None,rows)?;
        compact(&mut attend,Some(&rotate),rows)?;
        assert_eq!((rotate.params[7],rotate.params[14]),(900+half,1));
        assert_eq!((attend.params[3],attend.params[8]),(900+half,1));
        let mut wrong=Command {op:11,..Command::default()};
        wrong.params[6..8].copy_from_slice(&[900,900+full+512]);
        assert!(compact(&mut wrong,None,rows).is_err());
        attend.params[3]=900+full;
        assert!(compact(&mut attend.clone(),None,rows).is_err());
        assert!(compact(&mut attend.clone(),Some(&attend),rows).is_err());
        assert!(compact(&mut attend,Some(&rotate),rows+1).is_err());
    }
    Ok(())
}

#[test]
fn lowers_a_window_of_sixteen_without_a_head() -> io::Result<()> {
    use super::{arena::Arena, gguf::Tensor};
    let op = |op, y, p: &[u32]| {
        let mut c = Command { op, x:1, y, z:1, ..Command::default() };
        c.params[..p.len()].copy_from_slice(p);
        c
    };
    let mut dir=Directory { tensors:Default::default(),metadata:Default::default(),base:0 };
    let (mut weights,mut wide,mut group)=(Vec::new(),Vec::new(),Vec::new());
    // The same program for a window and, with other rows, for a group.
    for (list,n,rows) in [(&mut wide,16,70),(&mut group,128,90)] {
        for layer in 0..40 {
            if layer<10 {
                list.extend([op(11,n,&[0,0,0,0,0,0,900,900+131*512]),op(12,n,&[0,0,900,900+131*512])]);
            }
            list.extend([op(3,n,&[rows]),op(5,n,&[0,32,48,256,8])]);
            for (i,s) in ["gate_exps","gate_exps_hi","up_exps","up_exps_hi"].iter().enumerate() {
                let name=format!("blk.{layer}.ffn_{s}.weight");
                let kind=if i%2==0 {67} else {64};
                dir.tensors.insert(name.clone(),Tensor {shape:vec![2048,512,128],kind,bytes:0,offset:0});
                let mut m=op(16,1,&[20,if i<2 {300} else {500},2048,512,n,kind,432,8,32,42,0]);
                m.weight=(4*layer+i) as u32;
                if n==16 { weights.push(name); }
                list.push(m);
            }
            list.extend([op(6,8*n,&[300,500,900,512,512]),op(3,n,&[rows])]);
        }
    }
    let mut target=Target { arena:Arena::default(),hidden:2,lookup:40,winners:50,weights,serial:vec![],
        triple:vec![],wide,wide_hidden:70,wide_lookup:80,group,group_hidden:90,group_lookup:95,
        private:0,capacity:131,top_k:131 };
    let out=target.schedule(&dir,16,1.5)?;
    // The rows of the window, every layer grouped for 128 slots, FP16
    // caches and no winner selection.
    assert_eq!((out[0].op,out[0].y,&out[0].params[..3]),(17,16,&[70,80,1.5f32.to_bits()][..]));
    assert_eq!((out.len(),out.last().unwrap().op),(1+10*2+40*6,3));
    let groups: Vec<_>=out.iter().filter(|c| c.op==93).map(|c| (c.params[0],c.params[1],c.params[2])).collect();
    assert_eq!(groups,(0..40).map(|layer| (32,layer,128)).collect::<Vec<_>>());
    assert_eq!(out.iter().filter(|c| c.op==89 && c.params[4]==16).count(),40);
    assert!(out.iter().all(|c| !matches!(c.op,16|18|90|91) && c.params[30]==0));
    assert!(out.iter().filter(|c| c.op==11).all(|c| c.params[7]==900+131*256 && c.params[14]==1));
    assert!(out.iter().filter(|c| c.op==12).all(|c| c.params[3]==900+131*256 && c.params[8]==1));
    // A group is lowered in the same way, for 1,024 slots and its own rows.
    let layers=target.schedule(&dir,128,1.5)?;
    assert_eq!((layers[0].op,layers[0].y,&layers[0].params[..3]),(17,128,&[90,95,1.5f32.to_bits()][..]));
    assert_eq!(layers.len(),out.len());
    assert!(layers.iter().zip(&out).all(|(a,b)| a.op==b.op && a.weight==b.weight));
    assert!(layers.iter().filter(|c| c.op==93).map(|c| (c.params[1],c.params[2])).eq((0..40).map(|layer| (layer,1024))));
    assert_eq!(layers.iter().filter(|c| c.op==89 && c.params[4]==128).count(),40);
    assert!(layers.iter().filter(|c| c.op==12).all(|c| c.params[3]==900+131*256 && c.params[8]==1));
    target.group.clear();
    assert!(target.schedule(&dir,128,1.5).is_err());
    // Only 16 positions, a recorded program and one that ends at an injection.
    assert!(target.schedule(&dir,8,1.5).is_err() && target.schedule(&dir,4,1.5).is_err());
    target.wide.pop();
    assert!(target.schedule(&dir,16,1.5).is_err());
    target.wide.clear();
    assert!(target.schedule(&dir,16,1.5).is_err());
    Ok(())
}

#[cfg(test)]
pub(crate) const HEAD_NAMES: [&str; 5] = ["blk.0.any.weight", "output_hc_down.weight", "output_hc_up.weight",
                                          "output_hi.weight", "output_lo.weight"];

/// 40 overlapped layers with two injections each, then the output head.
#[cfg(test)]
pub(crate) fn head_sample() -> Vec<Command> {
    let op = |op, y, weight, p: &[u32]| {
        let mut c = Command { op, x:1, y, z:1, weight, ..Command::default() };
        c.params[..p.len()].copy_from_slice(p);
        c
    };
    let mut program = Vec::new();
    for c in super::overlap::sample() {
        program.push(c);
        if c.op==7 { program.extend([op(3,3,0,&[2,c.params[4]]); 2]); }
    }
    program[0].params[0] = 2;
    program.pop();
    program = super::overlap::overlap(&program, 400_000, false).unwrap();
    program.extend([
        op(0,3,0,&[2,600_000]), op(4,3,0,&[600_000,500_000,8192]), op(16,1,1,&[500_000,630_000]),
        op(1,3,0,&[630_000,631_000]), op(4,3,0,&[631_000,500_000,256]), op(16,1,2,&[500_000,640_000]),
        op(2,3,0,&[600_000,640_000,670_000]), op(16,1,3,&[670_000,700_000]), op(16,1,4,&[670_000,900_000]),
        op(15,3,0,&[700_000,900_000,50_000,40_000]), op(18,3,0,&[40_000]),
    ]);
    program
}

#[test]
fn finds_only_the_exact_output_head() {
    let program = head_sample();
    let keep = program.len()-11;
    assert_eq!(head(&program,&HEAD_NAMES).unwrap(),keep);
    assert_eq!(program[keep-1].op,3);
    // PRISM transforms are optional. Without them the input is read directly.
    let mut raw = program.clone();
    for (at, input) in [(keep+4,631_000),(keep+1,600_000)] {
        raw.remove(at);
        raw[at].params[0] = input;
    }
    assert_eq!(head(&raw,&HEAD_NAMES).unwrap(),keep);
    let fails = |edit: &dyn Fn(&mut Vec<Command>)| {
        let mut changed = program.clone();
        edit(&mut changed);
        assert!(head(&changed,&HEAD_NAMES).is_err());
    };
    // A missing, extra, reordered or renamed command.
    for at in keep..program.len() { fails(&|p| { p.remove(at); }); }
    for op in [0,3,4,6,12,13,16] { for at in keep..=program.len() {
        fails(&|p| p.insert(at,Command { op,..p[keep] }));
    }}
    for at in keep..program.len()-1 { fails(&|p| p.swap(at,at+1)); }
    for (at,_) in program.iter().enumerate().filter(|(i,c)| *i>=keep && c.op==16) {
        for weight in [0,5] { fails(&|p| p[at].weight=weight); }
    }
    // A head weight inside a layer, a missing layer, another hidden state.
    fails(&|p| { let at=p.iter().position(|c| c.op==16).unwrap(); p[at].weight=4; });
    fails(&|p| { let at=p.iter().position(|c| c.op==3).unwrap(); p.remove(at); });
    fails(&|p| p[0].params[0]+=1);
    // Every operand of the chain is checked.
    for (at,slots) in [(0,2),(1,2),(2,2),(3,2),(4,2),(5,2),(6,3),(7,2),(8,2),(9,2),(10,1)] {
        for slot in 0..slots { fails(&|p| p[keep+at].params[slot]+=1); }
    }
    fails(&|p| p[keep+9].params[3]+=1);
    assert!(head(&[],&HEAD_NAMES).is_err() && head(&program[..1],&HEAD_NAMES).is_err());
}
