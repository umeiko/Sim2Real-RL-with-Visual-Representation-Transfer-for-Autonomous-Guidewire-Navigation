from . import hybrid
from . import vit

MODEL_MAPPING = {
    "VIT3_FC" : vit.VIT3_FC,
    "HYBRID_RESNET18_VITS_FC": hybrid.HYBRID_RESNET18_VITS_FC,
    "HYBRID_RESNET18_VIT4": hybrid.HYBRID_RESNET18_VIT4_FC,
    "HYBRID_RESNET18_VIT16": hybrid.HYBRID_RESNET18_VIT16_FC,
    "HYBRID_RESNET18_VIT24": hybrid.HYBRID_RESNET18_VIT24_FC,
}

# 尝试导入基于分割网络的 Actor-Critic 模型
try:
    from . import segmentation_ac
    MODEL_MAPPING.update({
        # 原始版本 (加载预训练权重)
        "SEG_UNET_AC": segmentation_ac.UNet_AC,
        "SEG_FCNLITE_AC": segmentation_ac.FCNLite_AC,
        "SEG_MOBILENETV2_AC": segmentation_ac.MobileNetV2_AC,
        "SEG_DEEPLABV3PLUS_AC": segmentation_ac.DeepLabV3Plus_AC,
        "SEG_SWINUNET_AC": segmentation_ac.SwinUNet_AC,
        # _FREEZE 版本 (加载预训练权重 + 冻结编码器)
        "SEG_UNET_AC_FREEZE": segmentation_ac.UNet_AC_Freeze,
        "SEG_FCNLITE_AC_FREEZE": segmentation_ac.FCNLite_AC_Freeze,
        "SEG_MOBILENETV2_AC_FREEZE": segmentation_ac.MobileNetV2_AC_Freeze,
        "SEG_DEEPLABV3PLUS_AC_FREEZE": segmentation_ac.DeepLabV3Plus_AC_Freeze,
        "SEG_SWINUNET_AC_FREEZE": segmentation_ac.SwinUNet_AC_Freeze,
        # _DRAFTER 版本 (全量微调，不加载预训练权重)
        "SEG_UNET_AC_DRAFTER": segmentation_ac.UNet_AC_Drafter,
        "SEG_FCNLITE_AC_DRAFTER": segmentation_ac.FCNLite_AC_Drafter,
        "SEG_MOBILENETV2_AC_DRAFTER": segmentation_ac.MobileNetV2_AC_Drafter,
        "SEG_DEEPLABV3PLUS_AC_DRAFTER": segmentation_ac.DeepLabV3Plus_AC_Drafter,
        "SEG_SWINUNET_AC_DRAFTER": segmentation_ac.SwinUNet_AC_Drafter,
    })
    print("[INFO] Segmentation AC networks loaded successfully.")
except ImportError as e:
    print(f"[WARNING] Could not load segmentation AC networks: {e}")
    print("[WARNING] Segmentation-based models (SEG_*) will not be available.")