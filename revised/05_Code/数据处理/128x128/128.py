import os
from PIL import Image
import glob

def resize_png_to_128x128(output_dir=None, quality=95, overwrite=False):
    """
    将当前目录下所有PNG图片调整为128x128像素大小
    
    参数:
    output_dir: 输出目录，如果为None则覆盖原文件
    quality: 图片质量 (1-100)
    overwrite: 是否覆盖原文件
    """
    # 获取当前目录下所有PNG文件
    png_files = glob.glob("*.png")
    
    if not png_files:
        print("当前目录下没有找到PNG文件")
        return
    
    print(f"找到 {len(png_files)} 个PNG文件")
    
    for i, file_path in enumerate(png_files, 1):
        try:
            # 打开图片
            with Image.open(file_path) as img:
                # 获取原始尺寸
                original_size = img.size
                filename = os.path.basename(file_path)
                
                # 确定输出路径
                if output_dir:
                    # 创建输出目录（如果不存在）
                    os.makedirs(output_dir, exist_ok=True)
                    output_path = os.path.join(output_dir, filename)
                elif overwrite:
                    output_path = file_path
                else:
                    # 在原文件名后添加_resized
                    name, ext = os.path.splitext(file_path)
                    output_path = f"{name}{ext}"
                
                # 调整图片大小为128x128
                resized_img = img.resize((128, 128), Image.Resampling.LANCZOS)
                
                # 保存图片
                resized_img.save(output_path, quality=quality, optimize=True)
                
                print(f"[{i}/{len(png_files)}] 已调整: {filename} "
                      f"({original_size[0]}x{original_size[1]} -> 128x128)")
                
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {e}")
    
    print("\n所有图片已调整完成！")

if __name__ == "__main__":
    # 检查是否安装了PIL库
    try:
        from PIL import Image
    except ImportError:
        print("需要安装Pillow库，请运行: pip install Pillow")
        exit(1)
    
    # 使用示例1：直接覆盖原文件
    # resize_png_to_128x128(overwrite=True)
    
    # 使用示例2：保存到resized文件夹
    # resize_png_to_128x128(output_dir="resized")
    
    # 使用示例3：在原文件名后添加_resized
    resize_png_to_128x128(quality=90)