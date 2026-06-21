package com.example.sensornode;

import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.SystemClock;
import android.util.Log;

import org.tensorflow.lite.Interpreter;

/**
 * Captures audio at 48 kHz and runs the TFLite CNN detector on every 10 ms hop.
 *
 * Physics: SW arrives FIRST, MB arrives SECOND.
 *   Δt = t_MB − t_SW > 0
 *
 * State machine:
 *   IDLE  ──(P_SW ≥ THR)──►  WAITING_MB
 *   WAITING_MB ──(P_MB ≥ THR, Δt in [10ms, 1500ms])──►  emit event, IDLE
 *   WAITING_MB ──(timeout > 1500ms)──►  IDLE
 *
 * CNN input:  float[1][960][1]  (per-window zero-mean / unit-variance normalised)
 * CNN output: float[1][3]       = [P(MB), P(SW), P(BG)]
 */
public class AudioProcessor implements Runnable {

    private static final String TAG = "AudioProcessor";

    // ── Audio constants ───────────────────────────────────────────────────────
    private static final int  SAMPLE_RATE  = 48_000;
    private static final int  WINDOW_SAMP  = 960;    // 20 ms
    private static final int  HOP_SAMP     = 480;    // 10 ms
    private static final long NS_PER_SAMP  = 1_000_000_000L / SAMPLE_RATE; // ≈20 833 ns
    private static final long NS_PER_HOP   = NS_PER_SAMP * HOP_SAMP;

    // ── Detection parameters ──────────────────────────────────────────────────
    private static final float CNN_THR      = 0.90f;
    private static final long  MIN_DT_NS    = 10_000_000L;      // 10 ms
    private static final long  MAX_DT_NS    = 1_500_000_000L;   // 1 500 ms
    private static final long  COOLDOWN_NS  = 2_000_000_000L;   // 2 s post-event blackout

    // ── Instance fields ───────────────────────────────────────────────────────
    private final String      sensorId;
    private final Interpreter tflite;
    private final EventSender sender;

    // Wall-clock reference (set once at construction; stable for the session)
    private final long epochMs;   // System.currentTimeMillis()  at construction
    private final long nanoRef;   // SystemClock.elapsedRealtimeNanos() at construction

    // State machine
    private enum State { IDLE, WAITING_MB }
    private State state       = State.IDLE;
    private long  tSwNs       = 0L;   // window-centre nanoseconds of SW detection
    private float confSw      = 0f;   // CNN P(SW) at detection moment
    private long  lastEventNs = 0L;   // nanoseconds of the last emitted event

    private volatile boolean running = false;
    private AudioRecord recorder;

    // Reusable TFLite buffers (allocated once to avoid per-hop GC pressure)
    private final float[][][] tfliteInput  = new float[1][WINDOW_SAMP][1];
    private final float[][]   tfliteOutput = new float[1][3];

    // ── Constructor ───────────────────────────────────────────────────────────
    public AudioProcessor(String sensorId, Interpreter tflite, EventSender sender) {
        this.sensorId = sensorId;
        this.tflite   = tflite;
        this.sender   = sender;
        this.epochMs  = System.currentTimeMillis();
        this.nanoRef  = SystemClock.elapsedRealtimeNanos();
    }

    // ── Lifecycle ─────────────────────────────────────────────────────────────
    public void start() {
        int minBufBytes = AudioRecord.getMinBufferSize(
                SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        // Use at least 4 hops to avoid overrun on slow phones
        int bufBytes = Math.max(minBufBytes, HOP_SAMP * 4 * 2 /* bytes per short */);

        recorder = new AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufBytes);

        if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
            Log.e(TAG, "AudioRecord failed to initialise");
            return;
        }

        recorder.startRecording();
        running = true;
        Thread t = new Thread(this, "AudioProcessor");
        t.setPriority(Thread.MAX_PRIORITY);
        t.start();
        Log.i(TAG, "Started — bufBytes=" + bufBytes);
    }

    public void stop() {
        running = false;
        if (recorder != null) {
            recorder.stop();
            recorder.release();
            recorder = null;
        }
        Log.i(TAG, "Stopped");
    }

    // ── Audio loop ────────────────────────────────────────────────────────────
    @Override
    public void run() {
        // Analysis window: [history (480 samples)] [current hop (480 samples)]
        // Stored as normalised floats to avoid repeated conversion.
        float[] window  = new float[WINDOW_SAMP];
        short[] hopPCM  = new short[HOP_SAMP];

        while (running) {
            int read = recorder.read(hopPCM, 0, HOP_SAMP);
            if (read <= 0) continue;

            // Timestamp at the end of this read; window centre is half a hop back
            long readEndNs  = SystemClock.elapsedRealtimeNanos();
            long centreNs   = readEndNs - NS_PER_HOP / 2;

            // Slide window: old current-hop → new history
            System.arraycopy(window, HOP_SAMP, window, 0, HOP_SAMP);
            for (int i = 0; i < read; i++) {
                window[HOP_SAMP + i] = hopPCM[i] / 32768.0f;
            }
            // Zero-pad tail if read < HOP_SAMP (rare, only on first reads)
            for (int i = read; i < HOP_SAMP; i++) {
                window[HOP_SAMP + i] = 0f;
            }

            // Per-window normalisation: zero mean, unit variance
            float mean = 0f;
            for (float s : window) mean += s;
            mean /= WINDOW_SAMP;

            float var = 0f;
            for (float s : window) var += (s - mean) * (s - mean);
            float std = (float) Math.sqrt(var / WINDOW_SAMP) + 1e-8f;

            for (int i = 0; i < WINDOW_SAMP; i++) {
                tfliteInput[0][i][0] = (window[i] - mean) / std;
            }

            // CNN inference
            tflite.run(tfliteInput, tfliteOutput);
            float pMB = tfliteOutput[0][0];
            float pSW = tfliteOutput[0][1];

            processWindow(pMB, pSW, centreNs);
        }
    }

    // ── State machine ─────────────────────────────────────────────────────────
    private void processWindow(float pMB, float pSW, long centreNs) {
        // Ignore anything inside the post-event cooldown
        if (lastEventNs != 0 && (centreNs - lastEventNs) < COOLDOWN_NS) return;

        switch (state) {

            case IDLE:
                // Wait for shockwave — it arrives FIRST
                if (pSW >= CNN_THR) {
                    tSwNs  = centreNs;
                    confSw = pSW;
                    state  = State.WAITING_MB;
                    Log.d(TAG, String.format("SW detected  P(SW)=%.3f", pSW));
                }
                break;

            case WAITING_MB:
                long dtNs = centreNs - tSwNs;

                // Timeout: SW was a false alarm, or MB was missed
                if (dtNs > MAX_DT_NS) {
                    Log.d(TAG, "Timeout waiting for MB — resetting");
                    state = State.IDLE;
                    // Re-enter IDLE logic in case this window itself is a SW
                    if (pSW >= CNN_THR) {
                        tSwNs  = centreNs;
                        confSw = pSW;
                        state  = State.WAITING_MB;
                    }
                    break;
                }

                // Muzzle blast confirmed — MB arrives SECOND
                if (pMB >= CNN_THR && dtNs >= MIN_DT_NS) {
                    float  dtSeconds   = dtNs / 1e9f;
                    float  confidence  = Math.min(confSw, pMB);
                    double tMbUtcSecs  = toUtcSeconds(centreNs);

                    Log.i(TAG, String.format(
                            "SHOT DETECTED  Δt=%.4f s  conf=%.2f  t_mb=%.3f",
                            dtSeconds, confidence, tMbUtcSecs));

                    sender.send(new com.example.sensornode.model.DetectionEvent(
                            sensorId, dtSeconds, tMbUtcSecs, confidence));

                    lastEventNs = centreNs;
                    state = State.IDLE;
                }
                break;
        }
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    /** Converts an elapsedRealtimeNanos timestamp to UTC epoch seconds. */
    private double toUtcSeconds(long nanos) {
        // epochMs + elapsed delta, converted to seconds
        return (epochMs + (nanos - nanoRef) / 1_000_000.0) / 1000.0;
    }
}
