package com.illareklab.abconlyone.detector

/**
 * Representa una detección realizada por el modelo YOLO.
 *
 * Las coordenadas están expresadas en píxeles del frame original
 * analizado por la cámara.
 */
data class BoundingBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val score: Float,
    val classId: Int,
    val label: String
)