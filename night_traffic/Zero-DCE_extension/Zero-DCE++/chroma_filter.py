"""Median filtering of the chroma channels of an 8-bit RGB image."""

import cv2


def filter_chroma_channels(rgb):
    luma, cr, cb = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))
    filtered = cv2.merge((luma, cv2.medianBlur(cr, 5), cv2.medianBlur(cb, 5)))
    return cv2.cvtColor(filtered, cv2.COLOR_YCrCb2RGB)
