plugins { id("com.android.asset-pack") }

// Hindi's speech and cleanup models: delivered only when the user adds Hindi.
assetPack {
    packName.set("models_hindi")
    dynamicDelivery { deliveryType.set("on-demand") }
}
