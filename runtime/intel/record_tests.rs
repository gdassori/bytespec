use super::*;

const CALLS: Dispatches = Dispatches { serial: 1585, verify: 1600, draft: 40, prime: 11 };

/// Synthetic rollout: commit 1, 2 and 3 tokens in turn, then finish serially.
/// All intervals are invented. They are not measurements.
fn fixture(start_ns: u64) -> (Trial, Reference) {
    let tokens: [u32; COUNT] = std::array::from_fn(|i| 100 + i as u32);
    let mut reference = Reference { first: 99, tokens, teacher: None };
    let mut teacher = tokens;
    let mut steps = Vec::new();
    let mut pos = 0;
    while pos < COUNT {
        if COUNT - pos < 3 {
            steps.push(Step { cursor: pos, batch: 1, winners: [tokens[pos], 0, 0], committed: 1,
                              verify_ns: 700, wall_ns: 800, ..Step::default() });
            pos += 1;
            continue;
        }
        let n = steps.len() % 3 + 1;
        let mut step = Step {
            cursor: pos, batch: 3, committed: n, predict_ns: [20, 21],
            proposals: [tokens[pos], tokens[pos + 1]],
            winners: [tokens[pos], tokens[pos + 1], tokens[pos + 2]],
            verify_ns: 900, wall_ns: 1100,
            draft_wall_ns: 50, gather_ns: 30, prime_wall_ns: 15, ..Step::default()
        };
        if n < 3 { step.proposals[n - 1] = 7; }
        step.prime_ns[..n - 1].fill(5);
        teacher[pos] = step.proposals[0];
        steps.push(step);
        pos += n;
    }
    reference.teacher = Some(teacher);
    (Trial { first: 99, tokens, steps, start_ns, elapsed_ns: 64_000, warm_ns: 1000 }, reference)
}

#[test]
fn writes_the_shared_fixture_once() {
    let (first, reference) = fixture(10_000);
    let trials = [first, fixture(75_000).0];
    let path = std::env::temp_dir().join(format!("b3-record-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let write = |arm, calls| write(&path, "synthetic", arm, &trials, calls, &reference, 9000);
    assert!(write("delta_mixer", &Dispatches { prime: 0, ..CALLS }).is_err());
    assert!(write("a\"b", &CALLS).is_err());
    assert!(!path.exists());
    let stats = write("delta_mixer", &CALLS).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let again = write("delta_mixer", &CALLS).unwrap_err();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(again.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(text, include_str!("record_fixture.json"));
    assert_eq!(stats, Stats { submissions: 33, proposals: 64, accepted: 31, serial_steps: 1,
                              committed: [11, 11, 10] });
}

#[test]
fn rejects_changed_predictions_and_timings() {
    type Change = fn(&mut Trial);
    let cases: [(&str, Change); 17] = [
        ("changed greedy sequence", |t| t.first += 1),
        ("changed greedy sequence", |t| t.tokens[63] += 1),
        ("invalid step schedule", |t| t.steps[1].cursor += 1),
        ("invalid step schedule", |t| t.steps[1].batch = 1),
        ("invalid verification timing", |t| t.steps[32].verify_ns = 801),
        ("invalid MTP proposals or stale prefix", |t| t.steps[2].proposals[0] += 1),
        ("invalid MTP proposals or stale prefix", |t| t.steps[0].winners[2] = VOCAB),
        ("invalid MTP acceptance", |t| t.steps[2].committed = 2),
        ("invalid MTP acceptance", |t| t.steps[1].winners[1] += 1),
        ("invalid MTP queue timing", |t| t.steps[0].predict_ns[1] = 0),
        ("invalid MTP queue timing", |t| t.steps[0].prime_ns[0] = 5),
        ("invalid MTP queue timing", |t| t.steps[2].prime_wall_ns = 9),
        ("invalid MTP queue timing", |t| t.steps[2].draft_wall_ns = 40),
        ("overlapping MTP and verification intervals", |t| t.steps[0].gather_ns = 136),
        ("invalid serial step", |t| t.steps[32].winners[0] += 1),
        ("incomplete MTP verification", |t| { t.steps.pop(); }),
        ("invalid trial timing or order", |t| t.elapsed_ns = 35_000),
    ];
    for (i, (message, change)) in cases.into_iter().enumerate() {
        let (mut trial, reference) = fixture(10_000);
        assert!(check_trial(&trial, &reference, 9000).is_ok());
        change(&mut trial);
        assert_eq!(check_trial(&trial, &reference, 9000), Err(message), "case {i}");
    }
}

#[test]
fn rejects_overlapping_trials_and_changed_discarded_winners() {
    let (_, mut reference) = fixture(0);
    let order = |start, previous| check_session(
        &[fixture(10_000).0, fixture(start).0], &reference, previous);
    assert!(order(75_000, 9000).is_ok());
    assert_eq!(order(74_999, 9000), Err("invalid trial timing or order"));
    assert_eq!(order(75_000, 9001), Err("invalid trial timing or order"));
    assert_eq!(check_session(&[], &reference, 0), Err("missing trials"));
    // Step 0 rejects its first proposal. The later winners are discarded.
    let mut trials = [fixture(10_000).0, fixture(75_000).0];
    trials[1].steps[0].winners[2] += 1;
    assert_eq!(check_session(&trials, &reference, 9000), Err("MTP rollout changed between trials"));
    // Only the teacher can detect a stale draft cache at a rejected proposal.
    let (mut stale, _) = fixture(10_000);
    stale.steps[0].proposals[0] += 1;
    assert_eq!(check_trial(&stale, &reference, 9000), Err("invalid MTP proposals or stale prefix"));
    reference.teacher = None;
    assert!(check_trial(&stale, &reference, 9000).is_ok());
}

#[test]
fn reports_each_verifier_length() {
    let (first, reference) = fixture(10_000);
    let trials = [first, fixture(75_000).0];
    let path = std::env::temp_dir().join(format!("b3-counts-{}.json", std::process::id()));
    let write = |calls: &[Dispatches]| write_per_trial(&path, "synthetic", &["control","short"],
        &trials, calls, &reference, 9000);
    assert!(write(&[CALLS]).is_err());
    assert!(write(&[CALLS, Dispatches { verify: 0, ..CALLS }]).is_err());
    write(&[CALLS, Dispatches { verify: 1480, ..CALLS }]).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    for (line, verify) in text.lines().skip(1).take(2).zip([1600, 1480]) {
        assert!(line.contains(&format!("\"dispatches\": {},", 32 * verify + 1585)));
    }
}
