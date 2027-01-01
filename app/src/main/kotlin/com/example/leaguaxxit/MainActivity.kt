package com.example.leaguaxxit

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.provider.Settings
import android.view.View
import android.view.WindowManager
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import rikka.shizuku.Shizuku
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MainActivity : AppCompatActivity() {

    private lateinit var mpm: MediaProjectionManager

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        mpm = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager

        if (!Settings.canDrawOverlays(this)) {
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                android.net.Uri.parse("package:$packageName")))
            return
        }

        if (!Shizuku.pingBinder()) {
            Shizuku.requestPermission(1)
            Shizuku.addRequestPermissionResultListener(
                object : Shizuku.OnRequestPermissionResultListener {
                    override fun onRequestPermissionResult(requestCode: Int, grantResult: Int) {
                        if (grantResult == 0) startCapture()
                    }
                })
            return
        }
        startCapture()
    }

    private fun startCapture() {
        startActivityForResult(mpm.createScreenCaptureIntent(), 100)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == 100 && resultCode == Activity.RESULT_OK && data != null) {
            val i = Intent(this, CaptureService::class.java).apply {
                putExtra("code", resultCode)
                putExtra("data", data)
            }
            startForegroundService(i)
            finish()
        }
    }
}

class CaptureService : Service() {

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private lateinit var overlay: OverlayView
    private lateinit var detector: Detector
    private val aim = HeadLock()
    private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())

    private val capW = 480
    private val capH = 270

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        startForeground(1, buildNotification())

        val code = intent?.getIntExtra("code", 0) ?: return START_NOT_STICKY
        val data = intent.getParcelableExtra<Intent>("data") ?: return START_NOT_STICKY

        val mpm = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projection = mpm.getMediaProjection(code, data)

        val dm = resources.displayMetrics

        imageReader = ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 3)
        virtualDisplay = projection?.createVirtualDisplay(
            "esp", capW, capH, dm.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader!!.surface, null, null
        )

        detector = Detector(this)
        setupOverlay(dm.widthPixels, dm.heightPixels)

        imageReader!!.setOnImageAvailableListener({ reader ->
            val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
            val bmp = Images.toBitmap(image, capW, capH)
            image.close()
            scope.launch {
                val boxes = detector.detect(bmp)
                val scaled = boxes.map { it.scale(capW, capH, dm.widthPixels, dm.heightPixels) }
                overlay.push(scaled)
                aim.onFrame(overlay.getLocked(), dm.widthPixels, dm.heightPixels)
            }
        }, Handler(Looper.getMainLooper()))

        return START_STICKY
    }

    private fun setupOverlay(w: Int, h: Int) {
        overlay = OverlayView(this)
        val lp = WindowManager.LayoutParams(
            w, h,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT
        )
        (getSystemService(WINDOW_SERVICE) as WindowManager).addView(overlay, lp)
    }

    private fun buildNotification(): Notification {
        val ch = NotificationChannel("esp", "ESP", NotificationManager.IMPORTANCE_LOW)
        (getSystemService(NOTIFICATION_SERVICE) as NotificationManager)
            .createNotificationChannel(ch)
        return NotificationCompat.Builder(this, "esp")
            .setContentTitle("LeagueMax HEADLOCK ativo")
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .build()
    }

    override fun onDestroy() {
        scope.cancel()
        virtualDisplay?.release()
        imageReader?.close()
        projection?.stop()
        super.onDestroy()
    }
}

data class Box(val rect: RectF, val conf: Float) {
    fun scale(srcW: Int, srcH: Int, dstW: Int, dstH: Int): Box {
        val sx = dstW.toFloat() / srcW
        val sy = dstH.toFloat() / srcH
        return Box(
            RectF(rect.left * sx, rect.top * sy, rect.right * sx, rect.bottom * sy),
            conf
        )
    }

    fun headPoint(): Pair<Float, Float> {
        val hx = rect.centerX()
        val hy = rect.top + rect.height() * 0.18f
        return hx to hy
    }
}

class Detector(context: Context) {

    private val tflite: Interpreter? = try {
        val model = FileUtil.loadMappedFile(context, "yolov8n_int8.tflite")
        val opts = Interpreter.Options().apply {
            setNumThreads(4)
            try { addDelegate(org.tensorflow.lite.nnapi.NnApiDelegate()) } catch (_: Throwable) {}
        }
        Interpreter(model, opts)
    } catch (_: Throwable) {
        null
    }

    fun detect(bmp: Bitmap): List<Box> {
        val interpreter = tflite ?: return emptyList()
        val size = 320
        val cw = (bmp.width * 0.65f).toInt()
        val ch = (bmp.height * 0.65f).toInt()
        val left = (bmp.width - cw) / 2
        val top = (bmp.height - ch) / 2
        val crop = Bitmap.createBitmap(bmp, left, top, cw, ch)
        val scaled = Bitmap.createScaledBitmap(crop, size, size, true)

        val input = ByteBuffer.allocateDirect(1 * size * size * 3)
            .order(ByteOrder.nativeOrder())
        val pixels = IntArray(size * size)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        for (p in pixels) {
            input.putFloat((p shr 16 and 0xFF) / 255f)
            input.putFloat((p shr 8 and 0xFF) / 255f)
            input.putFloat((p and 0xFF) / 255f)
        }
        input.rewind()

        val out = Array(1) { Array(84) { FloatArray(8400) } }
        interpreter.run(input, out)
        return postProcess(out[0], cw, ch, size, left, top)
    }

    private fun postProcess(
        out: Array<FloatArray>, cropW: Int, cropH: Int, size: Int, offX: Int, offY: Int
    ): List<Box> {
        val boxes = mutableListOf<Box>()
        val confThresh = 0.45f
        val n = out[0].size
        for (i in 0 until n) {
            var maxConf = 0f
            for (c in 4 until out.size) {
                if (out[c][i] > maxConf) maxConf = out[c][i]
            }
            if (maxConf < confThresh) continue
            val cx = out[0][i] * cropW / size + offX
            val cy = out[1][i] * cropH / size + offY
            val w = out[2][i] * cropW / size
            val h = out[3][i] * cropH / size
            boxes.add(Box(RectF(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), maxConf))
        }
        return nms(boxes, 0.5f)
    }

    private fun nms(boxes: List<Box>, iouThresh: Float): List<Box> {
        val sorted = boxes.sortedByDescending { it.conf }.toMutableList()
        val keep = mutableListOf<Box>()
        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            keep.add(best)
            sorted.removeAll { iou(best.rect, it.rect) > iouThresh }
        }
        return keep
    }

    private fun iou(a: RectF, b: RectF): Float {
        val l = maxOf(a.left, b.left)
        val t = maxOf(a.top, b.top)
        val r = minOf(a.right, b.right)
        val btm = minOf(a.bottom, b.bottom)
        val inter = maxOf(0f, r - l) * maxOf(0f, btm - t)
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union <= 0f) 0f else inter / union
    }
}

class OverlayView(context: Context) : View(context) {

    private var boxes: List<Box> = emptyList()
    private var locked: Box? = null

    private val boxPaint = Paint().apply {
        color = Color.RED
        style = Paint.Style.STROKE
        strokeWidth = 4f
        isAntiAlias = true
    }
    private val lockPaint = Paint().apply {
        color = Color.YELLOW
        style = Paint.Style.STROKE
        strokeWidth = 6f
        isAntiAlias = true
    }
    private val headPaint = Paint().apply {
        color = Color.CYAN
        style = Paint.Style.FILL
        isAntiAlias = true
    }
    private val linePaint = Paint().apply {
        color = Color.YELLOW
        strokeWidth = 2f
        isAntiAlias = true
    }
    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 28f
        isAntiAlias = true
    }
    private val fovPaint = Paint().apply {
        color = Color.argb(80, 255, 255, 0)
        style = Paint.Style.STROKE
        strokeWidth = 2f
    }

    fun push(fresh: List<Box>) {
        boxes = fresh
        locked = fresh
            .filter { it.conf > 0.55f }
            .minByOrNull {
                val (hx, hy) = it.headPoint()
                Math.hypot((hx - width / 2f).toDouble(), (hy - height / 2f).toDouble())
            }
        postInvalidate()
    }

    fun getLocked(): Box? = locked

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val cx = width / 2f
        val cy = height / 2f

        for (b in boxes) {
            val p = if (b == locked) lockPaint else boxPaint
            canvas.drawRect(b.rect, p)

            val (hx, hy) = b.headPoint()
            canvas.drawCircle(hx, hy, 10f, headPaint)
            canvas.drawText("%.0f%%".format(b.conf * 100), b.rect.left, b.rect.top - 8, textPaint)
        }

        locked?.let {
            val (hx, hy) = it.headPoint()
            canvas.drawLine(cx, cy, hx, hy, linePaint)
            canvas.drawCircle(hx, hy, 18f, lockPaint)
        }

        canvas.drawCircle(cx, cy, 400f, fovPaint)
    }
}

class HeadLock {
    var enabled = true
    var fovPx = 400f
    private val injector = Injector()

    fun onFrame(target: Box?, w: Int, h: Int) {
        if (!enabled || target == null) return
        val (hx, hy) = target.headPoint()
        val cx = w / 2f
        val cy = h / 2f
        val dist = Math.hypot((hx - cx).toDouble(), (hy - cy).toDouble())
        if (dist < 4.0) return

        val smooth = if (dist > 120f) 0.45f else 1.0f
        val nx = cx + (hx - cx) * smooth
        val ny = cy + (hy - cy) * smooth
        injector.moveTouch(nx, ny, w, h)
    }
}

class Injector {
    private var lastX = 0f
    private var lastY = 0f
    private var lastInject = 0L

    fun moveTouch(x: Float, y: Float, screenW: Int, screenH: Int) {
        val now = System.currentTimeMillis()
        if (now - lastInject < 16) return
        lastInject = now

        val dx = (x - lastX).toInt()
        val dy = (y - lastY).toInt()
        if (dx == 0 && dy == 0) return
        lastX = x
        lastY = y

        try {
            Shizuku.newProcess(
                arrayOf("sh", "-c", "input motionevent MOVE $x $y"),
                null, null
            )
        } catch (_: Throwable) { }
    }
}

object Images {
    fun toBitmap(image: Image, w: Int, h: Int): Bitmap {
        val plane = image.planes[0]
        val buffer: ByteBuffer = plane.buffer
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        val rowPadding = rowStride - pixelStride * w

        val bmp = Bitmap.createBitmap(
            w + rowPadding / pixelStride, h, Bitmap.Config.ARGB_8888
        )
        bmp.copyPixelsFromBuffer(buffer)
        return Bitmap.createBitmap(bmp, 0, 0, w, h)
    }
}
