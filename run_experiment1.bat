@echo off
echo ========================================
echo 实验一：VGG16 + VGG13 LEGO 拼接实验
echo ========================================

set KMP_DUPLICATE_LIB_OK=TRUE

echo.
echo [Step 1/4] 正在运行 SRI 掩码提取...
python extract_vgg_sri.py
if errorlevel 1 (
    echo SRI 掩码提取失败！
    pause
    exit /b 1
)

echo.
echo [Step 2/4] 正在运行模型组装...
python assemble_vgg_strict.py
if errorlevel 1 (
    echo 模型组装失败！
    pause
    exit /b 1
)

echo.
echo [Step 3/4] 正在运行微调训练...
python train_phase3_vgg_strict.py
if errorlevel 1 (
    echo 微调训练失败！
    pause
    exit /b 1
)

echo.
echo [Step 4/4] 正在运行模型评估...
python evaluate_per_class1.py
if errorlevel 1 (
    echo 模型评估失败！
    pause
    exit /b 1
)

echo.
echo ========================================
echo 实验一全部完成！
echo ========================================
pause
