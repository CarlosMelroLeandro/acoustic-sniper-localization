package com.example.sensornode;

import android.util.Log;

import com.google.gson.Gson;
import com.google.gson.JsonObject;

import java.io.IOException;

import okhttp3.Call;
import okhttp3.Callback;
import okhttp3.MediaType;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.RequestBody;
import okhttp3.Response;

/**
 * Registers this sensor's position with the Fusion Node once at startup.
 *
 * POST /api/sensors/  →  {"sensor_id": "…", "pos_x": …, "pos_y": …, "pos_z": …}
 *
 * The server returns 201 Created on first registration or 200 OK if the
 * sensor already exists (depending on the view implementation). Both are
 * treated as success here.
 *
 * Position units: metres, ENU frame, same origin as the Fusion Node config.
 * For field testing, measure offsets with a tape measure from a known origin,
 * or use the GPS→ENU helper in the MainActivity.
 */
public class SensorRegistrar {

    private static final String TAG          = "SensorRegistrar";
    private static final MediaType JSON_TYPE = MediaType.parse("application/json; charset=utf-8");

    private final OkHttpClient client  = new OkHttpClient();
    private final Gson         gson    = new Gson();

    public void register(String baseUrl,
                         String sensorId,
                         double posX,
                         double posY,
                         double posZ) {
        JsonObject body = new JsonObject();
        body.addProperty("sensor_id", sensorId);
        body.addProperty("pos_x",     posX);
        body.addProperty("pos_y",     posY);
        body.addProperty("pos_z",     posZ);

        RequestBody reqBody = RequestBody.create(body.toString(), JSON_TYPE);
        Request request = new Request.Builder()
                .url(baseUrl.replaceAll("/$", "") + "/api/sensors/")
                .post(reqBody)
                .build();

        client.newCall(request).enqueue(new Callback() {
            @Override
            public void onFailure(Call call, IOException e) {
                Log.e(TAG, "Registration failed: " + e.getMessage());
            }

            @Override
            public void onResponse(Call call, Response response) throws IOException {
                try (Response r = response) {
                    if (r.code() == 201 || r.code() == 200) {
                        Log.i(TAG, "Sensor registered: " + sensorId);
                    } else {
                        Log.w(TAG, "Unexpected HTTP " + r.code() + " — " + r.body().string());
                    }
                }
            }
        });
    }
}
