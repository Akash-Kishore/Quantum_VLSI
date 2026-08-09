Fix the GPU fallback in module1_placement/qaoa/tests/test_qaoa_circuit_stage2.py,
function _stage_2b().

CONFIRMED BY DIRECT TESTING (not guessing): AerSimulator(device="GPU") never
raises at construction time, even with zero GPU support present -- it builds
successfully regardless. The actual failure only happens at .run(), and it's
a plain RuntimeError ("Simulation device \"GPU\" is not supported on this
system"), NOT an AerError. The current try/except wraps the wrong call and
catches the wrong exception type, making the fallback dead code -- it will
never trigger, on any machine, under any condition.

CURRENT (broken) code:

    try:
        sim = AerSimulator(method="statevector", device="GPU")
    except AerError:
        print("  (GPU unavailable, falling back to CPU)")
        sim = AerSimulator(method="statevector", device="CPU")

    n_shots = 8192
    qc_t = transpile(qc, sim)
    result = sim.run(qc_t, shots=n_shots).result()
    counts = result.get_counts(qc_t)

REPLACE WITH: wrap the actual .run() call, catch both AerError and
RuntimeError (the real exception type), and fall back to a fresh CPU
simulator instance:

    n_shots = 8192
    sim = AerSimulator(method="statevector", device="GPU")
    try:
        qc_t = transpile(qc, sim)
        result = sim.run(qc_t, shots=n_shots).result()
    except (AerError, RuntimeError) as e:
        print(f"  (GPU execution failed ({e}), falling back to CPU)")
        sim = AerSimulator(method="statevector", device="CPU")
        qc_t = transpile(qc, sim)
        result = sim.run(qc_t, shots=n_shots).result()
    counts = result.get_counts(qc_t)

Also check module1_placement/qaoa/ (and any other file in the project) for
this same try/except-around-construction pattern -- if it was copied from
an earlier phase's viewer code, the same dead-fallback bug may exist there
too. Report back which files, if any, had the same pattern, and confirm
the corrected _stage_2b() still prints STAGE 2b/2c: PASS after the fix.

No action needed for Stage 2c or qaoa_circuit.py -- both already correct
and independently verified.
