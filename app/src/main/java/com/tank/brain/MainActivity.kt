package com.tank.brain

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.*
import android.hardware.usb.UsbManager
import android.os.Bundle
import android.os.SystemClock
import android.util.AttributeSet
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import com.hoho.android.usbserial.driver.UsbSerialPort
import com.hoho.android.usbserial.driver.UsbSerialProber
import java.io.ByteArrayOutputStream
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView
    private var objectDetector: ObjectDetector? = null
    private var usbPort: UsbSerialPort? = null
    private var boundCamera: androidx.camera.core.Camera? = null
    private val cameraExecutor = Executors.newSingleThreadExecutor()

    private var torchEnabled = false
    private var autoCatMode = false
    private var lastCatX = 0.5f
    private var lastCatSeenMs = 0L

    @Volatile private var latestJpeg: ByteArray? = null
    @Volatile private var latestDetections: List<DetectedBox> = emptyList()
    private var serverSocket: ServerSocket? = null

    data class DetectedBox(val rect: RectF, val label: String, val rawName: String, val score: Float, val isZoom: Boolean)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val root = FrameLayout(this)
        previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FIT_CENTER }
        overlayView = OverlayView(this, null)
        root.addView(previewView)
        root.addView(overlayView)

        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setBackgroundColor(Color.argb(175, 0, 0, 0))
            setPadding(20, 10, 20, 10)
        }

        val btnTorch = Button(this).apply {
            text = "СВЕТ: ВЫКЛ"
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.DKGRAY)
        }
        val btnAuto = Button(this).apply {
            text = "ОХОТА НА КОТА: ВЫКЛ"
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.DKGRAY)
        }

        btnTorch.setOnClickListener {
            torchEnabled = !torchEnabled
            btnTorch.text = if (torchEnabled) "СВЕТ: ВКЛ" else "СВЕТ: ВЫКЛ"
            btnTorch.setBackgroundColor(if (torchEnabled) Color.rgb(0, 140, 0) else Color.DKGRAY)
            boundCamera?.cameraControl?.enableTorch(torchEnabled)
            sendRawCmd(if (torchEnabled) "L:255\n" else "L:0\n")
        }

        btnAuto.setOnClickListener {
            autoCatMode = !autoCatMode
            btnAuto.text = if (autoCatMode) "ОХОТА НА КОТА: ВКЛ" else "ОХОТА НА КОТА: ВЫКЛ"
            btnAuto.setBackgroundColor(if (autoCatMode) Color.rgb(190, 90, 0) else Color.DKGRAY)
            if (!autoCatMode) sendRawCmd("M:0,0\n")
        }

        bar.addView(btnTorch)
        bar.addView(btnAuto)
        val params = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        ).apply { bottomMargin = 20 }

        root.addView(bar, params)
        setContentView(root)

        setupDetector()
        connectUsbSerial()
        startWebServer()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 101)
        }
    }
    private fun sendRawCmd(cmd: String) {
        try { usbPort?.write(cmd.toByteArray(), 10) } catch (_: Exception) {}
    }

    private fun connectUsbSerial() {
        try {
            val manager = getSystemService(Context.USB_SERVICE) as UsbManager
            val drivers = UsbSerialProber.getDefaultProber().findAllDrivers(manager)
            if (drivers.isNotEmpty()) {
                val connection = manager.openDevice(drivers[0].device) ?: return
                usbPort = drivers[0].ports[0].apply {
                    open(connection)
                    setParameters(115200, 8, UsbSerialPort.STOPBITS_1, UsbSerialPort.PARITY_NONE)
                }
            }
        } catch (_: Exception) {}
    }

    private fun setupDetector() {
        val baseOptions = try {
            BaseOptions.builder().setModelAssetPath("model.tflite").setDelegate(Delegate.GPU).build()
        } catch (_: Exception) {
            BaseOptions.builder().setModelAssetPath("model.tflite").build()
        }
        val options = ObjectDetector.ObjectDetectorOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.IMAGE)
            .setMaxResults(8)
            .setScoreThreshold(0.42f)
            .build()
        objectDetector = ObjectDetector.createFromOptions(this, options)
    }

    private fun runDualDetection(fullBmp: Bitmap): List<DetectedBox> {
        val det = objectDetector ?: return emptyList()
        val w = fullBmp.width
        val h = fullBmp.height
        val combined = mutableListOf<DetectedBox>()

        // 1. Полный широкий кадр
        val resFull = det.detect(BitmapImageBuilder(fullBmp).build())
        for (d in resFull.detections()) {
            val c = d.categories().firstOrNull() ?: continue
            val raw = c.categoryName().lowercase()
            if (raw == "cat" && c.score() < 0.55f) continue
            combined.add(DetectedBox(d.boundingBox(), overlayView.formatLabel(raw, c.score(), false), raw, c.score(), false))
        }

        // 2. Прицельный кроп 2.2x по центру пола и дверных проемов (видит далекого кота в коридоре)
        val cw = (w * 0.45f).toInt()
        val ch = (h * 0.45f).toInt()
        val cx = (w - cw) / 2
        val cy = ((h - ch) * 0.58f).toInt()
        val cropBmp = Bitmap.createBitmap(fullBmp, cx, cy, cw, ch)
        val resCrop = det.detect(BitmapImageBuilder(cropBmp).build())
        for (d in resCrop.detections()) {
            val c = d.categories().firstOrNull() ?: continue
            val raw = c.categoryName().lowercase()
            if (raw == "cat" && c.score() < 0.52f) continue
            val b = d.boundingBox()
            val mapped = RectF(cx + b.left, cy + b.top, cx + b.right, cy + b.bottom)
            combined.add(DetectedBox(mapped, overlayView.formatLabel(raw, c.score(), true), raw, c.score(), true))
        }
        return combined
    }

    private fun trackCatWithMemory(boxes: List<DetectedBox>, imgWidth: Int, imgHeight: Int) {
        val now = SystemClock.uptimeMillis()
        // Отсекаем фантомы на потолке/шкафу: кот не выше 75% кадра
        val cat = boxes.filter { it.rawName == "cat" && it.rect.height() < imgHeight * 0.75f }
            .maxByOrNull { it.score }

        if (cat != null) {
            val cx = cat.rect.centerX() / imgWidth.toFloat()
            val boxW = cat.rect.width() / imgWidth.toFloat()
            lastCatX = cx
            lastCatSeenMs = now
            val err = (cx - 0.5f) * 2f
            val forward = if (boxW < 0.34f) 155 else 0
            val left = (forward + err * 120).toInt().coerceIn(-255, 255)
            val right = (forward - err * 120).toInt().coerceIn(-255, 255)
            sendRawCmd("M:$left,$right\n")
        } else {
            val lostTime = now - lastCatSeenMs
            if (lostTime < 2800L && lastCatSeenMs > 0L) {
                // Погоня по памяти: крутимся в ту сторону, куда ушел кот
                val turn = if (lastCatX < 0.5f) -135 else 135
                sendRawCmd("M:$turn,${-turn}\n")
            } else {
                sendRawCmd("M:0,0\n")
            }
        }
    }
    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val analyzer = ImageAnalysis.Builder()
                .setTargetResolution(Size(800, 600))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            analyzer.setAnalyzer(cameraExecutor) { imageProxy ->
                val bitmap = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
                imageProxy.planes[0].buffer.rewind()
                bitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)

                val matrix = Matrix().apply { postRotate(imageProxy.imageInfo.rotationDegrees.toFloat()) }
                val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)

                val detections = runDualDetection(rotated)
                latestDetections = detections
                overlayView.updateBoxes(detections, rotated.width, rotated.height)
                if (autoCatMode) trackCatWithMemory(detections, rotated.width, rotated.height)

                // Готовим кадр с рамками для Sony Xperia E3
                val streamBmp = rotated.copy(Bitmap.Config.ARGB_8888, true)
                val c = Canvas(streamBmp)
                val p = Paint().apply { color = Color.GREEN; style = Paint.Style.STROKE; strokeWidth = 4f }
                val tp = Paint().apply { color = Color.GREEN; textSize = 26f; typeface = Typeface.DEFAULT_BOLD }
                for (b in detections) {
                    p.color = if (b.rawName == "cat") Color.YELLOW else Color.GREEN
                    tp.color = p.color
                    c.drawRect(b.rect, p)
                    c.drawText(b.label, b.rect.left, (b.rect.top - 6f).coerceAtLeast(24f), tp)
                }
                val baos = ByteArrayOutputStream()
                streamBmp.compress(Bitmap.CompressFormat.JPEG, 70, baos)
                latestJpeg = baos.toByteArray()

                imageProxy.close()
            }

            cameraProvider.unbindAll()
            val camera = cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analyzer)
            boundCamera = camera
            val minZoom = camera.cameraInfo.zoomState.value?.minZoomRatio ?: 0.6f
            camera.cameraControl.setZoomRatio(minZoom)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun startWebServer() {
        Thread {
            try {
                serverSocket = ServerSocket(8080)
                while (!isFinishing) {
                    val client = serverSocket?.accept() ?: break
                    Thread { handleClient(client) }.start()
                }
            } catch (_: Exception) {}
        }.start()
    }

    private fun handleClient(client: Socket) {
        try {
            val inp = client.getInputStream().bufferedReader()
            val req = inp.readLine() ?: return
            val out = client.getOutputStream()

            if (req.startsWith("GET /video")) {
                out.write("HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n".toByteArray())
                while (!client.isClosed && !isFinishing) {
                    val jpg = latestJpeg
                    if (jpg != null) {
                        val hdr = "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${jpg.size}\r\n\r\n"
                        out.write(hdr.toByteArray())
                        out.write(jpg)
                        out.write("\r\n".toByteArray())
                        out.flush()
                    }
                    Thread.sleep(30)
                }
            } else if (req.startsWith("GET /cmd?")) {
                val q = req.substringAfter("GET /cmd?").substringBefore(" ")
                if (q.startsWith("m=")) {
                    autoCatMode = false
                    sendRawCmd("M:${q.substringAfter("m=")}\n")
                } else if (q == "auto=1") {
                    autoCatMode = !autoCatMode
                    if (!autoCatMode) sendRawCmd("M:0,0\n")
                } else if (q == "light=1") {
                    torchEnabled = !torchEnabled
                    runOnUiThread { boundCamera?.cameraControl?.enableTorch(torchEnabled) }
                    sendRawCmd(if (torchEnabled) "L:255\n" else "L:0\n")
                }
                out.write("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK".toByteArray())
                out.flush()
                client.close()
            } else {
                val html = """
                    <html><head><meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
                    <style>body{margin:0;background:#111;color:#0f0;font-family:sans-serif;text-align:center}
                    img{width:100%;max-height:62vh;object-fit:contain;background:#000}
                    .grid{display:flex;justify-content:space-around;padding:6px}
                    button{width:28%;height:52px;font-size:16px;font-weight:bold;background:#222;color:#0f0;border:2px solid #0f0;border-radius:8px}
                    button:active{background:#0f0;color:#000}</style></head><body>
                    <img src="/video">
                    <div class="grid">
                      <button ontouchstart="c('m=-160,160')" ontouchend="c('m=0,0')">ВЛЕВО</button>
                      <button ontouchstart="c('m=180,180')" ontouchend="c('m=0,0')">ВПЕРЕД</button>
                      <button ontouchstart="c('m=160,-160')" ontouchend="c('m=0,0')">ВПРАВО</button>
                    </div>
                    <div class="grid">
                      <button onclick="c('auto=1')">ОХОТА КОТ</button>
                      <button ontouchstart="c('m=-160,-160')" ontouchend="c('m=0,0')">НАЗАД</button>
                      <button onclick="c('light=1')">СВЕТ</button>
                    </div>
                    <script>function c(p){var x=new XMLHttpRequest();x.open('GET','/cmd?'+p,true);x.send();}</script>
                    </body></html>
                """.trimIndent().toByteArray(Charsets.UTF_8)
                out.write("HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: ${html.size}\r\n\r\n".toByteArray())
                out.write(html)
                out.flush()
                client.close()
            }
        } catch (_: Exception) {}
    }

    override fun onDestroy() {
        super.onDestroy()
        try { serverSocket?.close() } catch (_: Exception) {}
        cameraExecutor.shutdown()
        objectDetector?.close()
        try { usbPort?.close() } catch (_: Exception) {}
    }
}

class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {
    private var boxes: List<MainActivity.DetectedBox> = emptyList()
    private var imgW = 1
    private var imgH = 1

    private val boxPaint = Paint().apply { color = Color.GREEN; style = Paint.Style.STROKE; strokeWidth = 5f }
    private val roiPaint = Paint().apply { color = Color.argb(90, 255, 255, 0); style = Paint.Style.STROKE; strokeWidth = 2f }
    private val textBgPaint = Paint().apply { color = Color.argb(180, 0, 0, 0); style = Paint.Style.FILL }
    private val textPaint = Paint().apply { color = Color.GREEN; textSize = 36f; typeface = Typeface.DEFAULT_BOLD }

    private val ruNames = mapOf(
        "person" to "Человек", "cat" to "КОТ!", "dog" to "Собака", "chair" to "Стул",
        "couch" to "Диван", "bed" to "Кровать", "dining table" to "Стол", "tv" to "Телевизор",
        "laptop" to "Ноутбук", "mouse" to "Мышка", "remote" to "Пульт", "keyboard" to "Клавиатура",
        "cell phone" to "Смартфон", "book" to "Книга", "clock" to "Часы", "bottle" to "Бутылка",
        "cup" to "Кружка", "backpack" to "Рюкзак", "sports ball" to "Мяч", "teddy bear" to "Игрушка"
    )

    fun formatLabel(raw: String, score: Float, isZoom: Boolean): String {
        val tag = if (isZoom) "[2x] " else ""
        return "$tag${ruNames[raw] ?: raw} ${(score * 100).toInt()}%"
    }

    fun updateBoxes(list: List<MainActivity.DetectedBox>, w: Int, h: Int) {
        boxes = list
        imgW = w
        imgH = h
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val scale = minOf(width.toFloat() / imgW, height.toFloat() / imgH)
        val offsetX = (width - imgW * scale) / 2f
        val offsetY = (height - imgH * scale) / 2f

        // Рамка зоны прицельного зума 2.2x по центру пола/дверей
        val cw = imgW * 0.45f * scale
        val ch = imgH * 0.45f * scale
        val cx = offsetX + (imgW * scale - cw) / 2f
        val cy = offsetY + (imgH * scale - ch) * 0.58f
        canvas.drawRect(cx, cy, cx + cw, cy + ch, roiPaint)

        for (b in boxes) {
            val rect = RectF(
                offsetX + b.rect.left * scale,
                offsetY + b.rect.top * scale,
                offsetX + b.rect.right * scale,
                offsetY + b.rect.bottom * scale
            )
            boxPaint.color = if (b.rawName == "cat") Color.YELLOW else Color.GREEN
            textPaint.color = boxPaint.color
            canvas.drawRect(rect, boxPaint)
            val tw = textPaint.measureText(b.label)
            canvas.drawRect(rect.left, rect.top - 44f, rect.left + tw + 14f, rect.top, textBgPaint)
            canvas.drawText(b.label, rect.left + 6f, rect.top - 10f, textPaint)
        }
    }
}
