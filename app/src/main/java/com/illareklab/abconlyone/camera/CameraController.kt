package com.illareklab.abconlyone.camera

import android.content.Context
import android.util.Log
import android.view.OrientationEventListener
import android.view.Surface
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class CameraController(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner,
    private val previewView: PreviewView,
    private val onFrame: (ImageProxy) -> Unit
) {

    companion object {
        private const val TAG = "CameraController"
    }

    private val analysisExecutor: ExecutorService =
        Executors.newSingleThreadExecutor()

    private var preview: Preview? = null
    private var imageAnalysis: ImageAnalysis? = null

    /**
     * Detecta la orientación física del teléfono y actualiza
     * la rotación tanto del Preview como del ImageAnalysis.
     */
    private val orientationListener =
        object : OrientationEventListener(context) {

            override fun onOrientationChanged(
                orientationDegrees: Int
            ) {
                if (orientationDegrees == ORIENTATION_UNKNOWN) {
                    return
                }

                val rotation = when {
                    orientationDegrees >= 315 ||
                            orientationDegrees < 45 -> {
                        Surface.ROTATION_0
                    }

                    orientationDegrees < 135 -> {
                        Surface.ROTATION_270
                    }

                    orientationDegrees < 225 -> {
                        Surface.ROTATION_180
                    }

                    else -> {
                        Surface.ROTATION_90
                    }
                }

                preview?.targetRotation = rotation
                imageAnalysis?.targetRotation = rotation
            }
        }

    /**
     * Inicia CameraX, la vista previa y el análisis de imágenes.
     */
    fun start() {
        val cameraProviderFuture =
            ProcessCameraProvider.getInstance(context)

        cameraProviderFuture.addListener(
            {
                try {
                    val cameraProvider =
                        cameraProviderFuture.get()

                    val cameraPreview =
                        Preview.Builder()
                            .build()
                            .also { previewUseCase ->
                                previewUseCase.setSurfaceProvider(
                                    previewView.surfaceProvider
                                )
                            }

                    preview = cameraPreview

                    val analysisUseCase =
                        ImageAnalysis.Builder()
                            .setBackpressureStrategy(
                                ImageAnalysis
                                    .STRATEGY_KEEP_ONLY_LATEST
                            )
                            .build()
                            .also { analysis ->
                                analysis.setAnalyzer(
                                    analysisExecutor
                                ) { imageProxy ->
                                    Log.d(
                                        TAG,
                                        "Frame recibido: " +
                                                "${imageProxy.width}x" +
                                                "${imageProxy.height}"
                                    )

                                    onFrame(imageProxy)
                                }
                            }

                    imageAnalysis = analysisUseCase

                    val cameraSelector =
                        CameraSelector.DEFAULT_BACK_CAMERA

                    cameraProvider.unbindAll()

                    cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        cameraSelector,
                        cameraPreview,
                        analysisUseCase
                    )

                    orientationListener.enable()

                    Log.d(TAG, "Cámara iniciada correctamente")
                } catch (exception: Exception) {
                    Log.e(
                        TAG,
                        "Error al iniciar CameraX",
                        exception
                    )
                }
            },
            ContextCompat.getMainExecutor(context)
        )
    }

    /**
     * Libera los recursos utilizados por la cámara.
     */
    fun shutdown() {
        orientationListener.disable()

        if (!analysisExecutor.isShutdown) {
            analysisExecutor.shutdown()
        }

        Log.d(TAG, "Controlador de cámara cerrado")
    }
}