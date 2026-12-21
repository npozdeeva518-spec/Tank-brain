package com.tank.brain

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.*
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.usb.UsbManager
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.util.AttributeSet
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetectorResult
import com.hoho.android.usbserial.driver.UsbSerialPort
import com.hoho.android.usbserial.driver.UsbSerialProber
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView
    private var objectDetector: ObjectDetector? = null
    private var usbPort: UsbSerialPort? = null
    private var boundCamera: androidx.camera.core.Camera? = null
    private val cameraExecutor = Executors.newSingleThreadExecutor()

    private var torchEnabled = false
    private var torchLevel = 3
    private var maxTorchLevel = 5
    private var backCameraId = "0"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        initTorchInfo()

        val root = FrameLayout(this)
        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
        }
        overlayView = OverlayView(this, null)
        root.addView(previewView)
        root.addView(overlayView)

        val controlBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(Color.argb(170, 0, 0, 0))
            setPadding(24, 12, 24, 12)
        }

        val btnTorch = Button(this).apply {
            text = "СВЕТ: ВЫКЛ"
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.DKGRAY)
        }

        val lblLevel = TextView(this).apply {
            text = " Яркость: $torchLevel/$maxTorchLevel "
            setTextColor(Color.GREEN)
            textSize = 16f
        }

        val seekBar = SeekBar(this).apply {
            max = (maxTorchLevel - 1).coerceAtLeast(1)
            progress = (torchLevel - 1).coerceAtLeast(0)
            layoutParams = LinearLayout.LayoutParams(360, LinearLayout.LayoutParams.WRAP_CONTENT)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                    torchLevel = progress + 1
                    lblLevel.text = " Яркость: $torchLevel/$maxTorchLevel "
                    if (torchEnabled) applyTorchState()
                }
                override fun onStartTrackingTouch(sb: SeekBar?) {}
                override fun onStopTrackingTouch(sb: SeekBar?) {}
            })
        }

        btnTorch.setOnClickListener {
            torchEnabled = !torchEnabled
            btnTorch.text = if (torchEnabled) "СВЕТ: ВКЛ" else "СВЕТ: ВЫКЛ"
            btnTorch.setBackgroundColor(if (torchEnabled) Color.rgb(0, 140, 0) else Color.DKGRAY)
            applyTorchState()
        }

        controlBar.addView(btnTorch)
        controlBar.addView(lblLevel)
        controlBar.addView(seekBar)

        val barParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        ).apply { bottomMargin = 20 }

        root.addView(controlBar, barParams)
        setContentView(root)

        setupDetector()
        connectUsbSerial()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 101)
        }
    }
    private fun initTorchInfo() {
        try {
            val cm = getSystemService(Context.CAMERA_SERVICE) as CameraManager
            for (id in cm.cameraIdList) {
                val chars = cm.getCameraCharacteristics(id)
                val facing = chars.get(CameraCharacteristics.LENS_FACING)
                val hasFlash = chars.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
                if (facing == CameraCharacteristics.LENS_FACING_BACK && hasFlash) {
                    backCameraId = id
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                        maxTorchLevel = chars.get(CameraCharacteristics.FLASH_INFO_STRENGTH_MAXIMUM_LEVEL) ?: 1
                        torchLevel = (maxTorchLevel / 2).coerceAtLeast(1)
                    }
                    break
                }
            }
        } catch (_: Exception) {}
    }

    private fun applyTorchState() {
        try {
            val cm = getSystemService(Context.CAMERA_SERVICE) as CameraManager
            if (!torchEnabled) {
                boundCamera?.cameraControl?.enableTorch(false)
                cm.setTorchMode(backCameraId, false)
            } else {
                boundCamera?.cameraControl?.enableTorch(true)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && maxTorchLevel > 1) {
                    cm.turnOnTorchWithStrengthLevel(backCameraId, torchLevel)
                } else {
                    cm.setTorchMode(backCameraId, true)
                }
            }
            val pwm = if (torchEnabled) (torchLevel * 255 / maxTorchLevel) else 0
            usbPort?.write("L:$pwm\n".toByteArray(), 10)
        } catch (_: Exception) {}
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        }
    }

    private fun setupDetector() {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath("model.tflite")
            .build()
        val options = ObjectDetector.ObjectDetectorOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setMaxResults(8)
            .setScoreThreshold(0.38f)
            .setResultListener { result, inputImage ->
                overlayView.updateResults(result, inputImage.width, inputImage.height)
                sendTankCommand(result, inputImage.width)
            }
            .build()
        objectDetector = ObjectDetector.createFromOptions(this, options)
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

    private fun sendTankCommand(result: ObjectDetectorResult, imgWidth: Int) {
        val port = usbPort ?: return
        val target = result.detections().firstOrNull()
        val cmd = if (target == null) {
            "M:0,0\n"
        } else {
            val cx = target.boundingBox().centerX() / imgWidth.toFloat()
            val err = (cx - 0.5f) * 2f
            val left = (150 + err * 100).toInt().coerceIn(-255, 255)
            val right = (150 - err * 100).toInt().coerceIn(-255, 255)
            "M:$left,$right\n"
        }
        try { port.write(cmd.toByteArray(), 10) } catch (_: Exception) {}
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }
            val analyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            analyzer.setAnalyzer(cameraExecutor) { imageProxy ->
                val bitmap = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
                imageProxy.planes[0].buffer.rewind()
                bitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)

                val matrix = Matrix().apply { postRotate(imageProxy.imageInfo.rotationDegrees.toFloat()) }
                val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
                val mpImage = BitmapImageBuilder(rotated).build()
                objectDetector?.detectAsync(mpImage, SystemClock.uptimeMillis())
                imageProxy.close()
            }

            val selector = CameraSelector.DEFAULT_BACK_CAMERA
            cameraProvider.unbindAll()
            val camera = cameraProvider.bindToLifecycle(this, selector, preview, analyzer)
            boundCamera = camera
            val minZoom = camera.cameraInfo.zoomState.value?.minZoomRatio ?: 0.6f
            camera.cameraControl.setZoomRatio(minZoom)
        }, ContextCompat.getMainExecutor(this))
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        objectDetector?.close()
        try { usbPort?.close() } catch (_: Exception) {}
    }
}

class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {
    private var results: ObjectDetectorResult? = null
    private var imgW = 1
    private var imgH = 1

    private val boxPaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 6f
    }
    private val textBgPaint = Paint().apply {
        color = Color.argb(180, 0, 0, 0)
        style = Paint.Style.FILL
    }
    private val textPaint = Paint().apply {
        color = Color.GREEN
        textSize = 42f
        typeface = Typeface.DEFAULT_BOLD
    }

    private val ruNames = mapOf(
        "person" to "Человек", "cat" to "Кот", "dog" to "Собака", "chair" to "Стул",
        "couch" to "Диван", "bed" to "Кровать", "dining table" to "Стол", "tv" to "Телевизор",
        "laptop" to "Ноутбук", "mouse" to "Мышка", "remote" to "Пульт", "keyboard" to "Клавиатура",
        "cell phone" to "Смартфон", "book" to "Книга", "clock" to "Часы", "bottle" to "Бутылка",
        "cup" to "Кружка", "fork" to "Вилка", "knife" to "Нож", "spoon" to "Ложка",
        "bowl" to "Миска", "banana" to "Банан", "apple" to "Яблоко", "backpack" to "Рюкзак",
        "handbag" to "Сумка", "suitcase" to "Чемодан", "sports ball" to "Мяч", "teddy bear" to "Игрушка",
        "scissors" to "Ножницы", "toothbrush" to "Зубная щетка", "potted plant" to "Цветок"
    )

    fun updateResults(res: ObjectDetectorResult, w: Int, h: Int) {
        results = res
        imgW = w
        imgH = h
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val res = results ?: return
        val scale = minOf(width.toFloat() / imgW, height.toFloat() / imgH)
        val offsetX = (width - imgW * scale) / 2f
        val offsetY = (height - imgH * scale) / 2f

        for (det in res.detections()) {
            val box = det.boundingBox()
            val rect = RectF(
                offsetX + box.left * scale,
                offsetY + box.top * scale,
                offsetX + box.right * scale,
                offsetY + box.bottom * scale
            )
            canvas.drawRect(rect, boxPaint)

            val cat = det.categories().firstOrNull() ?: continue
            val rawName = cat.categoryName().lowercase()
            val label = "${ruNames[rawName] ?: rawName} ${(cat.score() * 100).toInt()}%"
            val tw = textPaint.measureText(label)
            canvas.drawRect(rect.left, rect.top - 52f, rect.left + tw + 16f, rect.top, textBgPaint)
            canvas.drawText(label, rect.left + 8f, rect.top - 12f, textPaint)
        }
    }
}
