#!/usr/bin/env python3
"""
Audio Processor - Transcribes audio lectures using Faster-Whisper
Extracts timestamps and segments transcripts
"""

import os
import json
from typing import List, Dict, Tuple
from faster_whisper import WhisperModel
from datetime import timedelta


class AudioProcessor:
    """Process audio lectures into timestamped transcripts"""
    
    def __init__(self, model_size: str = "small", device: str = "cpu"):
        """
        Initialize audio processor with Faster-Whisper model
        
        Args:
            model_size: "tiny", "base", "small", "medium" (default: "small")
            device: "cpu" or "cuda" (default: "cpu")
        """
        self.model_size = model_size
        self.device = device
        self.model = None
        print(f"Audio Processor initialized (model will load on first use)")
    
    def _load_model(self):
        """Lazy load Whisper model (only when first needed)"""
        if self.model is None:
            print(f"Loading Whisper {self.model_size} model (this may take a moment)...")
            self.model = WhisperModel(self.model_size, device=self.device, compute_type="int8")
            print(f"✅ Whisper model loaded")
    
    def transcribe_audio(
        self, 
        audio_path: str, 
        language: str = None,
        metadata: Dict = None
    ) -> Tuple[List[Dict], Dict]:
        """
        Transcribe audio file into segments with timestamps
        
        Args:
            audio_path: Path to audio file (MP3, WAV, etc.)
            language: Language code ("en", "fr", etc.) - auto-detect if None
            metadata: Additional metadata (course_id, week, topic, etc.)
        
        Returns:
            Tuple of (segments, transcription_info)
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Load model if not already loaded
        self._load_model()
        
        print(f"Transcribing {os.path.basename(audio_path)}...")
        
        # Transcribe with Faster-Whisper
        segments_generator, info = self.model.transcribe(
            audio_path,
            language=language,
            beam_size=5,
            vad_filter=True,  # Voice activity detection
            vad_parameters=dict(min_silence_duration_ms=500)
        )
        
        # Convert generator to list and format segments
        segments = []
        for i, segment in enumerate(segments_generator):
            segment_dict = {
                "id": i,
                "start_time": segment.start,
                "end_time": segment.end,
                "start_time_formatted": self._format_timestamp(segment.start),
                "end_time_formatted": self._format_timestamp(segment.end),
                "text": segment.text.strip(),
                "confidence": segment.words[0].probability if segment.words else 0.0,
                "duration": segment.end - segment.start
            }
            
            # Add metadata
            if metadata:
                segment_dict.update({
                    "source": os.path.basename(audio_path),
                    "file_type": "audio_transcript",
                    **metadata
                })
            
            segments.append(segment_dict)
        
        # Transcription info
        transcription_info = {
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
            "duration_formatted": self._format_timestamp(info.duration),
            "total_segments": len(segments),
            "audio_file": os.path.basename(audio_path)
        }
        
        print(f"✅ Transcription complete: {len(segments)} segments in {transcription_info['duration_formatted']}")
        
        return segments, transcription_info
    
    def save_transcript(self, segments: List[Dict], output_path: str, format: str = "json"):
        """
        Save transcript to file
        
        Args:
            segments: List of segment dictionaries
            output_path: Output file path
            format: "json", "txt", or "srt"
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        if format == "json":
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(segments, f, indent=2, ensure_ascii=False)
        
        elif format == "txt":
            with open(output_path, 'w', encoding='utf-8') as f:
                for segment in segments:
                    f.write(f"[{segment['start_time_formatted']} - {segment['end_time_formatted']}]\n")
                    f.write(f"{segment['text']}\n\n")
        
        elif format == "srt":
            with open(output_path, 'w', encoding='utf-8') as f:
                for i, segment in enumerate(segments, start=1):
                    f.write(f"{i}\n")
                    f.write(f"{self._format_srt_timestamp(segment['start_time'])} --> ")
                    f.write(f"{self._format_srt_timestamp(segment['end_time'])}\n")
                    f.write(f"{segment['text']}\n\n")
        
        print(f"✅ Transcript saved: {output_path}")
    
    def merge_short_segments(self, segments: List[Dict], min_duration: float = 10.0) -> List[Dict]:
        """
        Merge segments that are too short into longer ones
        
        Args:
            segments: List of segment dictionaries
            min_duration: Minimum segment duration in seconds
        
        Returns:
            List of merged segments
        """
        if not segments:
            return segments
        
        merged = []
        current_segment = segments[0].copy()
        
        for segment in segments[1:]:
            current_duration = current_segment['end_time'] - current_segment['start_time']
            
            if current_duration < min_duration:
                # Merge with next segment
                current_segment['end_time'] = segment['end_time']
                current_segment['text'] += " " + segment['text']
                current_segment['duration'] = current_segment['end_time'] - current_segment['start_time']
            else:
                # Save current and start new
                merged.append(current_segment)
                current_segment = segment.copy()
        
        # Add last segment
        merged.append(current_segment)
        
        return merged
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds into MM:SS or HH:MM:SS"""
        td = timedelta(seconds=seconds)
        total_seconds = int(td.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        secs = total_seconds % 60
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        else:
            return f"{minutes:02d}:{secs:02d}"
    
    def _format_srt_timestamp(self, seconds: float) -> str:
        """Format timestamp for SRT subtitle format"""
        td = timedelta(seconds=seconds)
        total_seconds = int(td.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        secs = total_seconds % 60
        millis = int((seconds - total_seconds) * 1000)
        
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


# Test function
if __name__ == "__main__":
    print("🎤 Audio Processor Test")
    print("\nNOTE: Actual transcription requires an audio file.")
    print("This test demonstrates the processor initialization.\n")
    
    # Initialize processor
    processor = AudioProcessor(model_size="small", device="cpu")
    
    # Test timestamp formatting
    test_seconds = 3665.5  # 1 hour, 1 minute, 5.5 seconds
    formatted = processor._format_timestamp(test_seconds)
    srt_formatted = processor._format_srt_timestamp(test_seconds)
    
    print(f"✅ Timestamp formatting test:")
    print(f"   {test_seconds} seconds → {formatted}")
    print(f"   SRT format: {srt_formatted}")
    
    # Simulate segment structure
    sample_segment = {
        "id": 0,
        "start_time": 0.0,
        "end_time": 5.5,
        "start_time_formatted": "00:00",
        "end_time_formatted": "00:05",
        "text": "Today we will discuss recursion in programming.",
        "confidence": 0.95,
        "duration": 5.5
    }
    
    print(f"\n✅ Sample segment structure:")
    print(f"   {json.dumps(sample_segment, indent=2)}")
    
    print(f"\n💡 To transcribe actual audio:")
    print(f"   segments, info = processor.transcribe_audio('lecture.mp3')")
    print(f"   processor.save_transcript(segments, 'transcript.json')")
