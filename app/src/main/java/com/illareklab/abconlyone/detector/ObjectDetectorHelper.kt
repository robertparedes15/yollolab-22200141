package com.illareklab.abconlyone.detector

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

class ObjectDetectorHelper(
    private val context: Context,
    private val modelName: String = "yolov8n_person_fp16.tflite",
    private val inputSize: Int = 320,
    private val confThreshold: Float = 0.5f,
    private val iouThreshold: Float = 0.45f
) {

    companion object {
        private const val TAG = "ObjectDetectorHelper"

        // La clase "person" ocupa el índice 0 en COCO.
        private const val PERSON_CLASS_ID = 0
    }

    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null

    private lateinit var inputBuffer: ByteBuffer
    private lateinit var outputBuffer: FloatBuffer

    private var numBoxes: Int = 0

    init {
        setupInterpreter()
    }

    /**
     * Carga el modelo desde app/src/main/assets.
     */
    private fun loadModelFile(): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(modelName)

        FileInputStream(fileDescriptor.fileDescriptor).use { inputStream ->
            return inputStream.channel.map(
                FileChannel.MapMode.READ_ONLY,
                fileDescriptor.startOffset,
                fileDescriptor.declaredLength
            )
        }
    }

    /**
     * Inicializa LiteRT.
     *
     * Usa GPU si el dispositivo es compatible.
     * En caso contrario, utiliza CPU con cuatro hilos.
     */
    private fun setupInterpreter() {
        try {
            val options = Interpreter.Options()
            val compatibilityList = CompatibilityList()

            if (compatibilityList.isDelegateSupportedOnThisDevice) {
                gpuDelegate = GpuDelegate(
                    compatibilityList.bestOptionsForThisDevice
                )

                options.addDelegate(gpuDelegate)

                Log.d(TAG, "Detector inicializado con GPU")
            } else {
                options.setNumThreads(4)

                Log.d(TAG, "GPU no compatible. Detector inicializado con CPU")
            }

            interpreter = Interpreter(
                loadModelFile(),
                options
            )

            val outputShape = interpreter
                ?.getOutputTensor(0)
                ?.shape()
                ?: intArrayOf(1, 84, 2100)

            numBoxes = outputShape[2]

            /*
             * El modelo recibe:
             * [1, 3, 320, 320]
             *
             * Cada elemento es float32, por eso ocupa 4 bytes.
             */
            inputBuffer = ByteBuffer.allocateDirect(
                1 * 3 * inputSize * inputSize * 4
            ).apply {
                order(ByteOrder.nativeOrder())
            }

            outputBuffer = FloatBuffer.allocate(
                outputShape[1] * outputShape[2]
            )

            Log.d(
                TAG,
                "Modelo cargado: $modelName. " +
                        "Salida: ${outputShape.contentToString()}"
            )
        } catch (exception: Exception) {
            Log.e(
                TAG,
                "Error al inicializar el modelo",
                exception
            )
        }
    }

    /**
     * Ejecuta la detección sobre un Bitmap.
     */
    fun detect(originalBitmap: Bitmap): List<BoundingBox> {
        val currentInterpreter = interpreter ?: return emptyList()

        return try {
            val resizedBitmap = ImageUtils.letterbox(
                source = originalBitmap,
                targetSize = inputSize
            )

            inputBuffer.rewind()

            val pixels = IntArray(inputSize * inputSize)

            resizedBitmap.getPixels(
                pixels,
                0,
                inputSize,
                0,
                0,
                inputSize,
                inputSize
            )

            /*
             * Formato NCHW:
             *
             * Primero se escriben todos los valores rojos.
             * Después todos los verdes.
             * Finalmente todos los azules.
             */
            for (channel in 0 until 3) {
                for (index in pixels.indices) {
                    val pixel = pixels[index]

                    val normalizedValue = when (channel) {
                        0 -> ((pixel shr 16) and 0xFF) / 255f
                        1 -> ((pixel shr 8) and 0xFF) / 255f
                        2 -> (pixel and 0xFF) / 255f
                        else -> 0f
                    }

                    inputBuffer.putFloat(normalizedValue)
                }
            }

            outputBuffer.rewind()

            currentInterpreter.run(
                inputBuffer,
                outputBuffer
            )

            decodeOutput(
                originalWidth = originalBitmap.width,
                originalHeight = originalBitmap.height
            )
        } catch (exception: Exception) {
            Log.e(
                TAG,
                "Error durante la detección",
                exception
            )

            emptyList()
        }
    }

    /**
     * Convierte la salida de YOLO en BoundingBox.
     */
    private fun decodeOutput(
        originalWidth: Int,
        originalHeight: Int
    ): List<BoundingBox> {
        val detections = mutableListOf<BoundingBox>()

        outputBuffer.rewind()

        val rawOutput = FloatArray(outputBuffer.capacity())
        outputBuffer.get(rawOutput)

        /*
         * Reproduce la transformación letterbox utilizada
         * antes de la inferencia.
         */
        val scale = min(
            inputSize.toFloat() / originalWidth,
            inputSize.toFloat() / originalHeight
        )

        val paddingX =
            (inputSize - originalWidth * scale) / 2f

        val paddingY =
            (inputSize - originalHeight * scale) / 2f

        for (boxIndex in 0 until numBoxes) {

            /*
             * Las primeras cuatro filas contienen:
             * cx, cy, width, height.
             *
             * Desde la fila 4 empiezan las clases COCO.
             * La clase person es la primera: índice 0.
             */
            val personScore =
                rawOutput[
                    (PERSON_CLASS_ID + 4) * numBoxes + boxIndex
                ]

            if (personScore > confThreshold) {
                var centerX = rawOutput[boxIndex]
                var centerY = rawOutput[numBoxes + boxIndex]
                var width = rawOutput[2 * numBoxes + boxIndex]
                var height = rawOutput[3 * numBoxes + boxIndex]

                /*
                 * Algunos modelos devuelven coordenadas normalizadas.
                 * Si están entre 0 y 1, las convertimos a píxeles.
                 */
                if (
                    centerX <= 1f &&
                    centerY <= 1f &&
                    width <= 1f &&
                    height <= 1f
                ) {
                    centerX *= inputSize
                    centerY *= inputSize
                    width *= inputSize
                    height *= inputSize
                }

                val x1 =
                    (centerX - width / 2f - paddingX) / scale

                val y1 =
                    (centerY - height / 2f - paddingY) / scale

                val x2 =
                    (centerX + width / 2f - paddingX) / scale

                val y2 =
                    (centerY + height / 2f - paddingY) / scale

                detections.add(
                    BoundingBox(
                        x1 = x1.coerceIn(
                            0f,
                            originalWidth.toFloat()
                        ),
                        y1 = y1.coerceIn(
                            0f,
                            originalHeight.toFloat()
                        ),
                        x2 = x2.coerceIn(
                            0f,
                            originalWidth.toFloat()
                        ),
                        y2 = y2.coerceIn(
                            0f,
                            originalHeight.toFloat()
                        ),
                        score = personScore,
                        classId = PERSON_CLASS_ID,
                        label = "person"
                    )
                )
            }
        }

        return nonMaxSuppression(detections)
    }

    /**
     * Elimina cajas duplicadas que representan
     * a la misma persona.
     */
    private fun nonMaxSuppression(
        boxes: List<BoundingBox>
    ): List<BoundingBox> {
        val pendingBoxes = boxes
            .sortedByDescending { it.score }
            .toMutableList()

        val selectedBoxes = mutableListOf<BoundingBox>()

        while (pendingBoxes.isNotEmpty()) {
            val bestBox = pendingBoxes.removeAt(0)

            selectedBoxes.add(bestBox)

            pendingBoxes.removeAll { candidate ->
                candidate.classId == bestBox.classId &&
                        calculateIoU(bestBox, candidate) > iouThreshold
            }
        }

        return selectedBoxes
    }

    /**
     * Calcula el nivel de superposición entre dos cajas.
     */
    private fun calculateIoU(
        first: BoundingBox,
        second: BoundingBox
    ): Float {
        val intersectionX1 = max(first.x1, second.x1)
        val intersectionY1 = max(first.y1, second.y1)
        val intersectionX2 = min(first.x2, second.x2)
        val intersectionY2 = min(first.y2, second.y2)

        val intersectionArea =
            max(0f, intersectionX2 - intersectionX1) *
                    max(0f, intersectionY2 - intersectionY1)

        val firstArea =
            (first.x2 - first.x1) *
                    (first.y2 - first.y1)

        val secondArea =
            (second.x2 - second.x1) *
                    (second.y2 - second.y1)

        val unionArea =
            firstArea + secondArea - intersectionArea

        return if (unionArea <= 0f) {
            0f
        } else {
            intersectionArea / unionArea
        }
    }

    /**
     * Libera el intérprete y el delegado GPU.
     */
    fun close() {
        interpreter?.close()
        interpreter = null

        gpuDelegate?.close()
        gpuDelegate = null
    }
}