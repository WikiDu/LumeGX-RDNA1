//! A batch's draws launch only as far as something of their records is seen (`LARP_MESH_SEEN`).
//!
//! A card without mesh shaders draws the records of a mesh execution with a fixed number of vertices a
//! group: three for each triangle the program declares at most, in every group. What a group culled, or
//! never had, costs the card's geometry stages the same as what is seen, and an execution culled whole
//! costs as much as one in full view. How far the live triangles go is known once the compute pass has
//! run, on the card alone. So the programs write it down themselves (`larp_shader::emit::mesh_seen`),
//! into words behind the execution's place word that are a draw's arguments already: the vertices up to
//! the last live triangle of any group, and the groups up to the last with one. The draw takes them from
//! there. No live triangle is left out, and those drawn keep their order and their numbers.
//!
//! It costs the compute pass one or two atomics a wave that has live triangles, and the card one more
//! kind of wait in the barrier each batch has between its compute passes and its draws.
//!
//! `turns`: every [`TURN`] seconds the draws go the other way, with the same programs, and the log says
//! what a frame took each way, so that one run in one place compares them.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use larp_shader::emit::{Seen, mesh_seen};
use windows::Win32::Graphics::Direct3D12::*;

/// Seconds each way lasts.
const TURN: u64 = 10;
/// Milliseconds at the start of a turn whose frames are not counted: some were recorded before it.
const SETTLES: u64 = 1_000;
/// The longest frame counted, in ms: a longer one is a load or a hitch.
const LONGEST: f64 = 100.0;

/// Whether the places of batched records have room for what is said of them. (Tests have it, unless the switch is `0`.)
pub(crate) fn made() -> bool {
    mesh_seen() != Seen::No || (cfg!(test) && std::env::var("LARP_MESH_SEEN").as_deref() != Ok("0"))
}

/// Whether the clamp adds up what was launched, in words that `LARP_MESH_FULLEST=check` has for itself.
pub(crate) fn counted() -> bool {
    mesh_seen() == Seen::Counted && crate::pieces::fullest::mode() != crate::pieces::fullest::Mode::Check
}

/// Tests: [`now`] from now on: 1 off, 2 on.
#[cfg(test)]
pub(crate) static FOR_TEST: AtomicU8 = AtomicU8::new(0);
/// Since the last present a batch went the way of the turn.
static RAN: AtomicBool = AtomicBool::new(false);
/// The way the last batch went (`turns`): 0 none yet, 1 all, 2 what is seen.
static WAY: AtomicU8 = AtomicU8::new(0);

/// Whether the batch about to run draws only as far as something is seen.
pub(crate) fn now() -> bool {
    #[cfg(test)]
    return FOR_TEST.load(Relaxed) == 2;
    #[cfg(not(test))]
    {
        static CAN: OnceLock<bool> = OnceLock::new();
        let seen = mesh_seen();
        if seen == Seen::No {
            return false;
        }
        let can = *CAN.get_or_init(|| {
            let can = super::precise_on();
            tracing::info!(
                on = can,
                in_turns = seen == Seen::Counted,
                "mesh records: draws launch only as far as something is seen (LARP_MESH_SEEN; needs LARP_MESH_RECORDS_SYNC as it is by default)"
            );
            can
        });
        if !can || seen == Seen::Told {
            return can;
        }
        let on = seen_in(millis() / 1000 / TURN);
        RAN.store(true, Relaxed);
        if WAY.swap(1 + u8::from(on), Relaxed) != 1 + u8::from(on) {
            tracing::info!("mesh records: draws launch from now on: {}", WAYS[usize::from(on)]);
        }
        on
    }
}

const WAYS: [&str; 2] = ["all a group may have (as without LARP_MESH_SEEN)", "only as far as something is seen"];

fn seen_in(turn: u64) -> bool {
    turn % 2 == 1
}

/// Milliseconds since the first ask.
fn millis() -> u64 {
    static BEGAN: OnceLock<Instant> = OnceLock::new();
    BEGAN.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// After a batch's compute passes: the records written before its draws read them, and what the passes
/// said of them before the draws take it as their arguments.
pub(crate) fn after_compute(list: &crate::host::HostList, r: &super::Records) {
    super::in_one_call(list, &[super::TO_ARGUMENTS], Some((r, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_VERTEX_SHADING)));
}

/// The frames of one way.
struct Way {
    frames: u64,
    ms: f64,
    /// Frames by tenths of a millisecond, for the median.
    tenths: Vec<u32>,
    /// Frames and milliseconds of its last turn.
    last: (u64, f64),
}

impl Way {
    const fn new() -> Self {
        Self { frames: 0, ms: 0.0, tenths: Vec::new(), last: (0, 0.0) }
    }

    fn add(&mut self, ms: f64) {
        self.tenths.resize((LONGEST * 10.0) as usize + 1, 0);
        self.tenths[(ms * 10.0) as usize] += 1;
        self.frames += 1;
        self.ms += ms;
        self.last = (self.last.0 + 1, self.last.1 + ms);
    }

    /// The middle frame, in ms.
    fn median(&self) -> f64 {
        let mut before = 0;
        let at = self.tenths.iter().position(|&n| {
            before += u64::from(n);
            2 * before > self.frames
        });
        at.map_or(0.0, |tenths| tenths as f64 / 10.0)
    }

    fn said(&self) -> String {
        let mean = |frames: u64, ms: f64| ms / frames.max(1) as f64;
        format!(
            "{:.1} ms ({} frames), all its turns: middle {:.1}, mean {:.2} ({} frames)",
            mean(self.last.0, self.last.1),
            self.last.0,
            self.median(),
            mean(self.frames, self.ms),
            self.frames,
        )
    }
}

/// The frames of both ways, and the last present: its time and turn.
struct Frames {
    ways: [Way; 2],
    last: Option<(f64, u64)>,
}

impl Frames {
    const fn new() -> Self {
        Self { ways: [Way::new(), Way::new()], last: None }
    }

    /// A present at `ms`, behind a frame that drew mesh batches or not: the line to write, once both ways had a turn.
    fn presented(&mut self, ms: f64, drew: bool) -> Option<String> {
        let turn = (ms / 1000.0) as u64 / TURN;
        let (before, was) = self.last.replace((ms, turn))?;
        let mut line = None;
        if turn != was {
            if self.ways.iter().all(|w| w.last.0 != 0) && seen_in(was) {
                line = Some(format!("{}: {}; {}: {}", WAYS[1], self.ways[1].said(), WAYS[0], self.ways[0].said()));
            }
            self.ways[usize::from(seen_in(turn))].last = (0, 0.0);
        }
        let (into, took) = (ms - (turn * TURN * 1000) as f64, ms - before);
        // (Its frame whole within the turn, behind the first of it.)
        if drew && took < LONGEST && into - took >= SETTLES as f64 {
            self.ways[usize::from(seen_in(turn))].add(took);
        }
        line
    }
}

/// The swap chain presented.
pub(crate) fn presented() {
    static FRAMES: Mutex<Frames> = Mutex::new(Frames::new());
    if mesh_seen() != Seen::Counted {
        return;
    }
    // (To a tenth: the clock of [`now`].)
    static BEGAN: OnceLock<(Instant, u64)> = OnceLock::new();
    let (began, at) = BEGAN.get_or_init(|| (Instant::now(), millis()));
    let ms = began.elapsed().as_secs_f64() * 1000.0 + *at as f64;
    let line = FRAMES.lock().unwrap_or_else(|e| e.into_inner()).presented(ms, RAN.swap(false, Relaxed));
    if let Some(line) = line {
        tracing::info!("mesh records: a frame in the last turns, {line} (LARP_MESH_SEEN=turns)");
    }
}

/// Triangles since the last line: those the groups' most would launch, those up to the last seen, the live ones.
static TRIANGLES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// What a list's clamps found of the batches that had their places before.
#[cfg_attr(feature = "diagnostics", allow(dead_code))]
pub(crate) fn launched(counts: [u32; 3]) {
    TRIANGLES.iter().zip(counts).for_each(|(all, n)| _ = all.fetch_add(u64::from(n), Relaxed));
}

#[cfg(test)]
pub(crate) fn taken_for_test() -> [u64; 3] {
    TRIANGLES.each_ref().map(|t| t.swap(0, Relaxed))
}

/// The line of a window of `frames` frames.
pub(crate) fn window(frames: f64) {
    let [most, seen, live] = TRIANGLES.each_ref().map(|t| t.swap(0, Relaxed) as f64);
    if most == 0.0 {
        return;
    }
    let of = |n: f64| 100.0 * n / most;
    let frames = frames.max(1.0);
    tracing::info!(
        "mesh records: triangles a frame, in batches: all the groups may have {:.0}, as far as something is seen {:.0} ({:.1} %), \
         live {:.0} ({:.1} %) (LARP_MESH_SEEN=turns, whichever way they were drawn)",
        most / frames,
        seen / frames,
        of(seen),
        live / frames,
        of(live),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames of 30 ms one way and 25 the other, for `turns` turns: the lines said.
    fn run(frames: &mut Frames, turns: u64) -> Vec<String> {
        let (mut ms, mut lines) = (0.0, Vec::new());
        while ms < (turns * TURN * 1000) as f64 {
            let on = seen_in((ms / 1000.0) as u64 / TURN);
            ms += if on { 25.0 } else { 30.0 };
            lines.extend(frames.presented(ms, true));
        }
        lines
    }

    #[test]
    fn each_way_has_its_own_frames() {
        let mut frames = Frames::new();
        let lines = run(&mut frames, 5);
        // (After each turn of the second way.)
        assert_eq!(lines.len(), 2, "{lines:?}");
        let [all, seen] = &frames.ways;
        assert_eq!((all.median(), seen.median()), (30.0, 25.0));
        assert!((all.ms / all.frames as f64 - 30.0).abs() < 0.01 && (seen.ms / seen.frames as f64 - 25.0).abs() < 0.01);
        // Nine of ten seconds of each turn.
        assert!((640..=720).contains(&seen.frames), "{}", seen.frames);
        assert!(lines[1].starts_with("only as far as something is seen: 25.0 ms"), "{}", lines[1]);
        assert!(lines[1].contains("; all a group may have (as without LARP_MESH_SEEN): 30.0 ms"), "{}", lines[1]);
    }

    #[test]
    fn loads_menus_and_the_start_of_a_turn_do_not_count() {
        let mut frames = Frames::new();
        for (ms, drew) in [(1_500.0, true), (1_530.0, true), (1_560.0, false), (1_590.0, true), (3_000.0, true), (3_030.0, true)] {
            assert!(frames.presented(ms, drew).is_none());
        }
        assert_eq!(frames.ways[0].frames, 3);
        // The other way's first second, and the frame across it.
        for ms in [9_990.0, 10_020.0, 10_500.0, 10_980.0, 11_010.0, 11_040.0] {
            frames.presented(ms, true);
        }
        assert_eq!((frames.ways[0].frames, frames.ways[1].frames), (3, 1));
    }
}
