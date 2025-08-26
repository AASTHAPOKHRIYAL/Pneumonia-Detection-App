package com.example.pneumoniadetectionapp;

import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.view.View;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.Manifest;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;

import com.example.pneumoniadetectionapp.ml.ChestXray;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.support.image.TensorImage;
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer;

import java.io.IOException;

public class MainActivity extends AppCompatActivity {
    ImageView image;
    TextView result;
    Button select, capture, predict;
    Bitmap bitmap;
    ProgressBar progressBar;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        getPermission();

        result = findViewById(R.id.result);
        select = findViewById(R.id.select_image);
        capture = findViewById(R.id.capture_image);
        predict = findViewById(R.id.predict);
        image = findViewById(R.id.image_view);
        progressBar = findViewById(R.id.progressBar);

        // Button to select an image from gallery
        select.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                Intent intent = new Intent();
                intent.setAction(Intent.ACTION_GET_CONTENT);
                intent.setType("image/*");
                startActivityForResult(intent, 10);
            }
        });

        // Button to capture an image using the camera
        capture.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
                startActivityForResult(intent, 22);
            }
        });

        // Button to predict based on the loaded image
        predict.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                if (bitmap == null) {
                    Toast.makeText(MainActivity.this, "Please select or capture an image first.", Toast.LENGTH_SHORT).show();
                    return;
                }

                try {
                    progressBar.setVisibility(View.VISIBLE);
                    ChestXray model = ChestXray.newInstance(MainActivity.this);

                    // Normalize and preprocess the image
                    Bitmap scaledBitmap = Bitmap.createScaledBitmap(bitmap, 224, 224, true);
                    int[] intValues = new int[224 * 224];
                    scaledBitmap.getPixels(intValues, 0, scaledBitmap.getWidth(), 0, 0, scaledBitmap.getWidth(), scaledBitmap.getHeight());

                    float[] floatValues = new float[224 * 224 * 3];
                    for (int i = 0; i < intValues.length; ++i) {
                        final int val = intValues[i];
                        floatValues[i * 3 + 0] = ((val >> 16) & 0xFF) / 255.0f; // Red channel
                        floatValues[i * 3 + 1] = ((val >> 8) & 0xFF) / 255.0f;  // Green channel
                        floatValues[i * 3 + 2] = (val & 0xFF) / 255.0f;         // Blue channel
                    }

                    TensorBuffer inputFeature0 = TensorBuffer.createFixedSize(new int[]{1, 224, 224, 3}, DataType.FLOAT32);
                    inputFeature0.loadArray(floatValues);

                    // Model inference
                    ChestXray.Outputs outputs = model.process(inputFeature0);
                    TensorBuffer outputFeature0 = outputs.getOutputFeature0AsTensorBuffer();

                    // Decode the output to get class label and confidence
                    float[] scores = outputFeature0.getFloatArray();
                    int maxIdx = 0;
                    for (int i = 1; i < scores.length; i++) {
                        if (scores[i] > scores[maxIdx]) {
                            maxIdx = i;
                        }
                    }

                    String[] classLabels = {"Normal", "Pneumonia"};
                    String prediction = classLabels[maxIdx];
                    result.setText(prediction + " (Confidence: " + String.format("%.2f", scores[maxIdx] * 100) + "%)");

                    // Release the model resources
                    model.close();
                } catch (IOException e) {
                    result.setText("Error loading model.");
                }

                progressBar.setVisibility(View.GONE);
            }
        });
    }

    // Request camera permission
    void getPermission() {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(MainActivity.this, new String[]{Manifest.permission.CAMERA}, 20);
        }
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions, @NonNull int[] grantResults) {
        if (requestCode == 20) {
            if (grantResults.length > 0) {
                if (grantResults[0] != PackageManager.PERMISSION_GRANTED) {
                    this.getPermission();
                }
            }
        }
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        if (requestCode == 10) {
            if (data != null) {
                Uri uri = data.getData();
                try {
                    bitmap = MediaStore.Images.Media.getBitmap(this.getContentResolver(), uri);
                    image.setImageBitmap(bitmap);
                } catch (IOException e) {
                    throw new RuntimeException(e);
                }
            }
        } else if (requestCode == 22) {
            if (data != null && data.getExtras() != null) {
                bitmap = (Bitmap) data.getExtras().get("data");
                image.setImageBitmap(bitmap);
            }
        }
        super.onActivityResult(requestCode, resultCode, data);
    }
}
