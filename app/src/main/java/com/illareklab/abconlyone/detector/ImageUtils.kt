package com.illareklab.abconlyone.detector

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream

object ImageUtils {

    /**
     * Convierte un frame ImageProxy en formato YUV_420_888
     * a un Bitmap ARGB_8888 correctamente orientado.
     */
    fun imageProxyToBitmap(image: ImageProxy): Bitmap {
        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer

        val ySize = yBuffer.remaining()
        val uSize = uBuffer.remaining()
        val vSize = vBuffer.remaining()

        val nv21 = ByteArray(ySize + uSize + vSize)

        yBuffer.get(nv21, 0, ySize)
        vBuffer.get(nv21, ySize, vSize)
        uBuffer.get(nv21, ySize + vSize, uSize)

        val yuvImage = YuvImage(
            nv21,
            android.graphics.ImageFormat.NV21,
            image.width,
            image.height,
            null
        )

        val outputStream = ByteArrayOutputStream()

        yuvImage.compressToJpeg(
            Rect(0, 0, image.width, image.height),
            90,
            outputStream
        )

        val bytes = outputStream.toByteArray()

        val bitmap = BitmapFactory.decodeByteArray(
            bytes,
            0,
            bytes.size
        )

        val rotationDegrees = image.imageInfo.rotationDegrees

        return if (rotationDegrees != 0) {
            val matrix = Matrix().apply {
                postRotate(rotationDegrees.toFloat())
            }

            Bitmap.createBitmap(
                bitmap,
                0,
                0,
                bitmap.width,
                bitmap.height,
                matrix,
                true
            )
        } else {
            bitmap
        }
    }

    /**
     * Redimensiona la imagen a targetSize × targetSize sin deformarla.
     *
     * Mantiene la relación de aspecto y rellena con negro
     * el espacio restante.
     */
    fun letterbox(
        source: Bitmap,
        targetSize: Int
    ): Bitmap {
        val output = Bitmap.createBitmap(
            targetSize,
            targetSize,
            Bitmap.Config.ARGB_8888
        )

        val canvas = android.graphics.Canvas(output)
        canvas.drawColor(android.graphics.Color.BLACK)

        val scale = minOf(
            targetSize.toFloat() / source.width,
            targetSize.toFloat() / source.height
        )

        val newWidth = (source.width * scale).toInt()
        val newHeight = (source.height * scale).toInt()

        val scaledBitmap = Bitmap.createScaledBitmap(
            source,
            newWidth,
            newHeight,
            true
        )

        val left = (targetSize - newWidth) / 2f
        val top = (targetSize - newHeight) / 2f

        canvas.drawBitmap(
            scaledBitmap,
            left,
            top,
            null
        )

        return output
    }
}