package com.example.sensornode;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.SharedPreferences;
import android.os.IBinder;
import android.util.Log;

import androidx.core.app.NotificationCompat;

import org.tensorflow.lite.Interpreter;

import java.io.IOException;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.io.FileInputStream;

/**
 * Foreground service that owns the audio capture loop.
 *
 * Lifecycle:
 *   MainActivity calls startForegroundService(intent) → onStartCommand
 *   MainActivity calls stopService(intent)            → onDestroy
 *
 * The service reads its configuration from SharedPreferences keys defined
 * in MainActivity (SERVER_URL, SENSOR_ID, POS_X, POS_Y, POS_Z).
 */
public class SensorService extends Service {

    private static final String TAG          = "SensorService";
    private static final String CHANNEL_ID   = "sensor_node_channel";
    private static final int    NOTIF_ID     = 1;
    private static final String TFLITE_ASSET = "detector.tflite";

    public static final String PREF_FILE   = "sensor_prefs";
    public static final String KEY_URL     = "server_url";
    public static final String KEY_SENSOR  = "sensor_id";
    public static final String KEY_POS_X   = "pos_x";
    public static final String KEY_POS_Y   = "pos_y";
    public static final String KEY_POS_Z   = "pos_z";

    private AudioProcessor  processor;
    private Interpreter     tflite;

    // ── Service entry points ──────────────────────────────────────────────────

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        createNotificationChannel();
        startForeground(NOTIF_ID, buildNotification());

        SharedPreferences prefs = getSharedPreferences(PREF_FILE, MODE_PRIVATE);
        String url      = prefs.getString(KEY_URL,    "http://192.168.1.50:8000");
        String sensorId = prefs.getString(KEY_SENSOR, "phone_01");
        double posX     = Double.parseDouble(prefs.getString(KEY_POS_X, "0.0"));
        double posY     = Double.parseDouble(prefs.getString(KEY_POS_Y, "0.0"));
        double posZ     = Double.parseDouble(prefs.getString(KEY_POS_Z, "1.5"));

        // Register sensor position with Fusion Node (non-blocking)
        new SensorRegistrar().register(url, sensorId, posX, posY, posZ);

        // Load TFLite model
        try {
            tflite = new Interpreter(loadModelFile());
            Log.i(TAG, "TFLite model loaded");
        } catch (IOException e) {
            Log.e(TAG, "Cannot load detector.tflite — check assets/", e);
            stopSelf();
            return START_NOT_STICKY;
        }

        EventSender sender = new EventSender(url);
        processor = new AudioProcessor(sensorId, tflite, sender);
        processor.start();

        Log.i(TAG, "Service started  sensor=" + sensorId + "  server=" + url);
        return START_STICKY;
    }

    @Override
    public void onDestroy() {
        if (processor != null) processor.stop();
        if (tflite    != null) tflite.close();
        super.onDestroy();
        Log.i(TAG, "Service destroyed");
    }

    @Override
    public IBinder onBind(Intent intent) { return null; }

    // ── TFLite model loading ──────────────────────────────────────────────────

    /**
     * Loads the TFLite model from assets/ using a MappedByteBuffer.
     * The file must not be compressed (aaptOptions.noCompress "tflite").
     */
    private MappedByteBuffer loadModelFile() throws IOException {
        android.content.res.AssetFileDescriptor fd =
                getAssets().openFd(TFLITE_ASSET);
        FileInputStream fis = new FileInputStream(fd.getFileDescriptor());
        FileChannel channel = fis.getChannel();
        return channel.map(FileChannel.MapMode.READ_ONLY,
                           fd.getStartOffset(), fd.getDeclaredLength());
    }

    // ── Notification ──────────────────────────────────────────────────────────

    private void createNotificationChannel() {
        NotificationChannel channel = new NotificationChannel(
                CHANNEL_ID,
                "Sensor Node",
                NotificationManager.IMPORTANCE_LOW);
        channel.setDescription("Acoustic sensor running in background");
        getSystemService(NotificationManager.class).createNotificationChannel(channel);
    }

    private Notification buildNotification() {
        Intent stopIntent = new Intent(this, MainActivity.class);
        PendingIntent pi = PendingIntent.getActivity(
                this, 0, stopIntent,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);

        return new NotificationCompat.Builder(this, CHANNEL_ID)
                .setContentTitle("Sensor Node active")
                .setContentText("Listening for acoustic events…")
                .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                .setContentIntent(pi)
                .setOngoing(true)
                .build();
    }
}
