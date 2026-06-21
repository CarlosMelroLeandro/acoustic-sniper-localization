package com.example.sensornode;

import android.Manifest;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.widget.Button;
import android.widget.EditText;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import java.util.ArrayList;
import java.util.List;

/**
 * Minimal UI:
 *   - Configuration fields (URL, sensor ID, position)
 *   - START / STOP button
 *   - Status line updated from SensorService broadcasts (future work)
 *
 * All config is persisted in SharedPreferences so it survives app restarts.
 */
public class MainActivity extends AppCompatActivity {

    private static final int PERM_REQUEST = 100;

    private EditText etUrl, etSensorId, etPosX, etPosY, etPosZ;
    private Button   btnToggle;
    private TextView tvStatus;

    private boolean serviceRunning = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        etUrl      = findViewById(R.id.et_url);
        etSensorId = findViewById(R.id.et_sensor_id);
        etPosX     = findViewById(R.id.et_pos_x);
        etPosY     = findViewById(R.id.et_pos_y);
        etPosZ     = findViewById(R.id.et_pos_z);
        btnToggle  = findViewById(R.id.btn_toggle);
        tvStatus   = findViewById(R.id.tv_status);

        loadPrefs();

        btnToggle.setOnClickListener(v -> {
            if (serviceRunning) {
                stopSensor();
            } else {
                requestPermissionsAndStart();
            }
        });
    }

    @Override
    protected void onStop() {
        super.onStop();
        savePrefs();
    }

    // ── Start / stop ──────────────────────────────────────────────────────────

    private void requestPermissionsAndStart() {
        List<String> needed = new ArrayList<>();
        for (String p : new String[]{
                Manifest.permission.RECORD_AUDIO,
                Manifest.permission.ACCESS_FINE_LOCATION}) {
            if (ContextCompat.checkSelfPermission(this, p) != PackageManager.PERMISSION_GRANTED) {
                needed.add(p);
            }
        }
        if (needed.isEmpty()) {
            startSensor();
        } else {
            ActivityCompat.requestPermissions(this,
                    needed.toArray(new String[0]), PERM_REQUEST);
        }
    }

    @Override
    public void onRequestPermissionsResult(int requestCode,
                                            @NonNull String[] permissions,
                                            @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == PERM_REQUEST) {
            for (int r : grantResults) {
                if (r != PackageManager.PERMISSION_GRANTED) {
                    Toast.makeText(this,
                            "Microphone and location permissions are required",
                            Toast.LENGTH_LONG).show();
                    return;
                }
            }
            startSensor();
        }
    }

    private void startSensor() {
        savePrefs();
        Intent intent = new Intent(this, SensorService.class);
        startForegroundService(intent);
        serviceRunning = true;
        btnToggle.setText(R.string.btn_stop);
        tvStatus.setText(R.string.status_running);
    }

    private void stopSensor() {
        stopService(new Intent(this, SensorService.class));
        serviceRunning = false;
        btnToggle.setText(R.string.btn_start);
        tvStatus.setText(R.string.status_stopped);
    }

    // ── Preferences ───────────────────────────────────────────────────────────

    private void savePrefs() {
        getSharedPreferences(SensorService.PREF_FILE, MODE_PRIVATE)
                .edit()
                .putString(SensorService.KEY_URL,    etUrl.getText().toString().trim())
                .putString(SensorService.KEY_SENSOR,  etSensorId.getText().toString().trim())
                .putString(SensorService.KEY_POS_X,   etPosX.getText().toString().trim())
                .putString(SensorService.KEY_POS_Y,   etPosY.getText().toString().trim())
                .putString(SensorService.KEY_POS_Z,   etPosZ.getText().toString().trim())
                .apply();
    }

    private void loadPrefs() {
        SharedPreferences p = getSharedPreferences(SensorService.PREF_FILE, MODE_PRIVATE);
        etUrl.setText(p.getString(SensorService.KEY_URL,    "http://192.168.1.50:8000"));
        etSensorId.setText(p.getString(SensorService.KEY_SENSOR, "phone_01"));
        etPosX.setText(p.getString(SensorService.KEY_POS_X, "0.0"));
        etPosY.setText(p.getString(SensorService.KEY_POS_Y, "0.0"));
        etPosZ.setText(p.getString(SensorService.KEY_POS_Z, "1.5"));
    }
}
