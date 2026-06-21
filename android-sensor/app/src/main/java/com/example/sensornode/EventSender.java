package com.example.sensornode;

import android.util.Log;

import com.example.sensornode.model.DetectionEvent;
import com.google.gson.Gson;

import java.io.IOException;

import okhttp3.Call;
import okhttp3.Callback;
import okhttp3.MediaType;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.RequestBody;
import okhttp3.Response;

/**
 * Sends DetectionEvent objects to POST /api/events/ asynchronously.
 * Thread-safe; OkHttpClient manages its own thread pool.
 */
public class EventSender {

    private static final String TAG          = "EventSender";
    private static final MediaType JSON_TYPE = MediaType.parse("application/json; charset=utf-8");

    private final OkHttpClient client;
    private final Gson         gson;
    private final String       baseUrl;   // e.g. "http://192.168.1.50:8000"

    public EventSender(String baseUrl) {
        this.baseUrl = baseUrl.replaceAll("/$", ""); // strip trailing slash
        this.client  = new OkHttpClient();
        this.gson    = new Gson();
    }

    /** Fire-and-forget: sends the event in OkHttp's background thread. */
    public void send(DetectionEvent event) {
        String json = gson.toJson(event);
        Log.d(TAG, "Sending: " + json);

        RequestBody body = RequestBody.create(json, JSON_TYPE);
        Request request  = new Request.Builder()
                .url(baseUrl + "/api/events/")
                .post(body)
                .build();

        client.newCall(request).enqueue(new Callback() {
            @Override
            public void onFailure(Call call, IOException e) {
                Log.e(TAG, "POST /api/events/ failed: " + e.getMessage());
            }

            @Override
            public void onResponse(Call call, Response response) throws IOException {
                try (Response r = response) {
                    if (r.isSuccessful()) {
                        Log.i(TAG, "Event accepted  HTTP " + r.code());
                    } else {
                        Log.w(TAG, "Server error HTTP " + r.code() + " — " + r.body().string());
                    }
                }
            }
        });
    }
}
