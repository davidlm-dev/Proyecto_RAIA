using System;
using System.Collections.Generic;
using UnityEngine;

namespace ProyectoRAIA.LicensePlateAR
{
    [Serializable]
    public class SvmModelData
    {
        public int charWidth;
        public int charHeight;
        public int cellSize;
        public int orientationBins;
        public int numClasses;
        public int numFeatures;
        public string[] classes;
        public float[] weights;
        public float[] intercept;
    }

    public readonly struct IntRect
    {
        public readonly int X;
        public readonly int Y;
        public readonly int Width;
        public readonly int Height;

        public int Right => X + Width;
        public int Bottom => Y + Height;
        public float CenterX => X + Width * 0.5f;
        public float CenterY => Y + Height * 0.5f;
        public int Area => Width * Height;

        public IntRect(int x, int y, int width, int height)
        {
            X = x;
            Y = y;
            Width = width;
            Height = height;
        }
    }

    public readonly struct CharRecognition
    {
        public readonly IntRect Box;
        public readonly string Label;
        public readonly float Confidence;

        public CharRecognition(IntRect box, string label, float confidence)
        {
            Box = box;
            Label = label;
            Confidence = confidence;
        }
    }

    public class PlateRecognitionResult
    {
        /// <summary>
        /// Rectángulo normalizado en coordenadas de viewport [0..1] (origen abajo-izquierda para Unity).
        /// </summary>
        public Rect ViewportRect;

        public string Text;
        public string RawText;
        public float Confidence;
        public string DetectorSource;
        public List<CharRecognition> Characters = new List<CharRecognition>();
    }
}
