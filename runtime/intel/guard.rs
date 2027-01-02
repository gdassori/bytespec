//! ThinkPad admission and immutable cache checks outside the timed trials.
use std::{fs::{self,File}, io::{self,Read,Write,Seek}, os::unix::fs::MetadataExt,
          path::{Path,PathBuf}, process::{Command,Stdio}, thread, time::{Duration,Instant}};

const CORE: &str = "d175eb2e45806fc09daa81bba28b6c91bf854e6ecc4f58b9285d25f68bb2dfef";
const TABLE: &str = "01c2943116acf0c179a65b781fd56832534a88a1e9333120d0d8e4fda12a3719";
fn denied() -> io::Error { io::Error::other("native device or model admission failed") }

fn online() -> io::Result<()> {
    for item in fs::read_dir("/sys/class/power_supply")? {
        let p=item?.path();
        if fs::read_to_string(p.join("type")).unwrap_or_default().trim()=="Mains"
            && fs::read_to_string(p.join("online")).unwrap_or_default().trim()=="1" {return Ok(());}
    }
    Err(denied())
}

fn hardware() -> io::Result<()> {
    online()?;
    for (key,id) in [("vendor",0x8086),("device",0x7d51),("revision",3)] {
        let path=Path::new("/sys/class/drm/renderD128/device").join(key);
        let raw=fs::read_to_string(path)?;
        if u32::from_str_radix(raw.trim().trim_start_matches("0x"),16).ok()!=Some(id) {
            return Err(denied());
        }
    }
    File::options().read(true).write(true).open("/dev/dri/renderD128")?;
    let cpu=fs::read_to_string("/proc/cpuinfo")?;
    let mut flags=cpu.lines().filter(|l| l.starts_with("flags")).peekable();
    if !cpu.lines().any(|l| l.starts_with("model name") && l.contains("255H"))
        || flags.peek().is_none() || flags.any(|l| ["avx2","bmi2","fma","f16c"].iter()
            .any(|&f| !l.split_whitespace().any(|word| word==f)))
        || thread::available_parallelism()?.get()<6 {return Err(denied());}
    if available_kib()?<14*1024*1024 {return Err(denied());}
    Ok(())
}

/// MemAvailable of the whole system.
pub fn available_kib() -> io::Result<u64> {
    let mem=fs::read_to_string("/proc/meminfo")?;
    mem.lines().find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1)).and_then(|n| n.parse().ok()).ok_or_else(denied)
}

#[derive(PartialEq)]
struct Identity(u64,u64,u64,i64,i64,u32,u32);

fn identity(path:&Path) -> io::Result<Identity> {
    let m=fs::symlink_metadata(path)?;
    if !m.is_file() {return Err(denied());}
    Ok(Identity(m.dev(),m.ino(),m.len(),m.ctime(),m.ctime_nsec(),m.mode(),m.uid()))
}

pub struct Verified {
    path:PathBuf,
    before:Identity,
    pub file:File,
}

impl Verified {
    pub fn check(&self) -> io::Result<()> {
        let m=self.file.metadata()?;
        if identity(&self.path)?!=self.before || (m.dev(),m.ino())!=(self.before.0,self.before.1) {
            return Err(denied());
        }
        Ok(())
    }

    fn open(root:&Path, digest:&str, size:u64, uid:u32) -> io::Result<Self> {
        let path=root.join(digest);
        let before=identity(&path)?;
        if before.2!=size || before.5 & 0o7777 != 0o400 || before.6!=uid {return Err(denied());}
        let file=File::open(&path)?;
        let mut result=Self{path,before,file};
        result.check()?;
        let mut child=Command::new("/usr/bin/sha256sum").stdin(Stdio::piped())
            .stdout(Stdio::piped()).spawn()?;
        let sent=(|| -> io::Result<()> {
            let mut pipe=child.stdin.take().ok_or_else(denied)?;
            let mut buf=vec![0;1024*1024];
            let mut left=size;
            while left>0 {
                let n=left.min(buf.len() as u64) as usize;
                result.file.read_exact(&mut buf[..n])?;
                pipe.write_all(&buf[..n])?;
                left-=n as u64;
                if (size-left)%(32*1024*1024)==0 {
                    online()?;
                    thread::sleep(Duration::from_millis(50));
                }
            }
            Ok(())
        })();
        let out=child.wait_with_output()?;
        sent?;
        if !out.status.success() || out.stdout!=format!("{digest}  -\n").as_bytes() {return Err(denied());}
        result.check()?;
        result.file.rewind()?;
        Ok(result)
    }
}

pub fn admit(root:&Path) -> io::Result<(Verified,Verified)> {
    hardware()?;
    let uid=fs::metadata("/proc/self")?.uid();
    let m=fs::symlink_metadata(root)?;
    if uid==0 || !m.is_dir() || m.uid()!=uid || m.mode()&0o077!=0 {return Err(denied());}
    let core=Verified::open(root,CORE,11_052_561_504,uid)?;
    let table=Verified::open(root,TABLE,21_760_490_400,uid)?;
    core.check()?;
    hardware()?;
    let begin=Instant::now();
    thread::Builder::new().name("power-watch".into()).spawn(move || loop {
        if online().is_err() || begin.elapsed()>=Duration::from_secs(1200) {
            eprintln!("B3 power or runtime guard stopped the trial");
            std::process::exit(1);
        }
        thread::sleep(Duration::from_millis(100));
    })?;
    Ok((core,table))
}

pub fn finish(core:&Verified,table:&Verified) -> io::Result<()> {
    online()?;
    core.check()?;
    table.check()
}
