#@Author: Selim Soufargi
import speech_recognition as sr
from pydub import AudioSegment
import os
from ffmpeg import FFmpeg
from nltk.tokenize import word_tokenize
import nltk
from pydub.utils import make_chunks
from torch.nn.functional import rrelu

nltk.download('punkt')
nltk.download('punkt_tab')
AUDIO_CHUNKED_PATH = "./video_transcriptions/audio/"
VIDEO_MKV_PATH = "./video_transcriptions/dialogs/"
VIDEO_MP4_PATH = './video_transcriptions/mp4/'
TEXT_TRANSCRIPTIONS_PATH = './video_transcriptions/text/'
filenames = [file_name for file_name in os.listdir(VIDEO_MKV_PATH)]

AudioSegment.converter = 'C:\\FFmpeg\\bin\\ffmpeg.exe'
AudioSegment.ffmpeg = 'C:\\FFmpeg\\bin\\ffmpeg.exe'
AudioSegment.ffprobe = 'C:\\FFmpeg\\bin\\ffprobe.exe'


def transcribe(abs_full_path):
    with sr.AudioFile(abs_full_path) as source:
        audio_text = r.record(source)
        # Recognize the speech in the audio
    try:
        text = r.recognize_google(audio_text, language='en-US', show_all=True)
        result_highest_con = text["alternative"][0]["transcript"]
        print(result_highest_con)
    except sr.UnknownValueError:
        result_highest_con = ""
        print("Could not understand")

    sentence_tokens = word_tokenize(result_highest_con)
    print(sentence_tokens)
    return sentence_tokens


def write_transcription(text_filepath,sentence_tokens):
    f = open(text_filepath, "a")
    f.write(' '.join(sentence_tokens))
    f.close()
    return


# Initialize recognizer class (for recognizing the speech)
r = sr.Recognizer()
for filename in filenames:
    mp4_filepath = os.path.abspath(VIDEO_MP4_PATH) + "\\" + filename.split(".")[0] + ".mp4"
    mkv_filepath = os.path.abspath(VIDEO_MKV_PATH) + "\\" + filename
    audio_file_path = os.path.abspath(AUDIO_CHUNKED_PATH) + "\\" + filename.split(".")[0] + ".wav"
    if not os.path.exists(mp4_filepath):
        FFmpeg().option("y").input(mkv_filepath).output(os.path.abspath(mp4_filepath)).execute()
    # Load the video file if it doesn't exist
    if not os.path.exists(audio_file_path):
        video = AudioSegment.from_file(mp4_filepath, format="mp4")
        audio = video.set_channels(1).set_frame_rate(16000).set_sample_width(2)
        audio.export(audio_file_path, format="wav")
    # The wav file does not exceed 10Mo
    total_in_mb = os.path.getsize(audio_file_path) / (1024 * 1024)
    if total_in_mb > 10:
        # create chunks and put them in the same folder as the initial audio file
        chunks_count = int(total_in_mb / 10) + 1
        audio_seg = AudioSegment.from_wav(audio_file_path)
        total_in_ms = len(audio_seg)
        chunk_length_ms = total_in_ms / (chunks_count)
        chunks = make_chunks(audio_seg, chunk_length_ms)
        current_chunks_dir = os.path.abspath(AUDIO_CHUNKED_PATH) + "\\" + \
                             audio_file_path.split("\\")[-1].split(".")[0] + "\\"
        os.mkdir(current_chunks_dir)
        for idx, chunk in enumerate(chunks):
            new_file_name = audio_file_path.split("\\")[-1].split(".")[0] + str(idx) + ".wav"
            new_path = current_chunks_dir + new_file_name
            chunk.export(new_path, format="wav")
        # remove original wav (exceeding the 10MO of size)
        os.remove(audio_file_path)
# transcribe audio into text and save as txt files
chunked_filenames = [file_name for file_name in os.listdir(AUDIO_CHUNKED_PATH)]
# Open the audio file
for file_name in chunked_filenames:
    abs_full_path = os.path.abspath(AUDIO_CHUNKED_PATH) + "\\" + file_name
    if os.path.isdir(abs_full_path):
        # write transcribed content for every video in /video_transcriptions/nao_user_dialog_1.txt
        audio_filepath = os.path.abspath(AUDIO_CHUNKED_PATH) + "\\" + file_name + "\\"

        for inner_file_name in os.listdir(abs_full_path):
            transcribed_dialog = transcribe(audio_filepath + inner_file_name)
            dir_path = os.path.abspath(TEXT_TRANSCRIPTIONS_PATH)+"\\"+ file_name +"\\"
            text_filepath = dir_path + inner_file_name.split(".")[0]+".txt"
            if not os.path.exists(dir_path):
                os.mkdir(dir_path)
            write_transcription(text_filepath,transcribed_dialog)
    if os.path.isfile(abs_full_path):
        # write transcribed content for every video in /video_transcriptions/nao_user_dialog_1.txt
        transcribed_dialog = transcribe(abs_full_path)
        text_filepath = os.path.abspath(TEXT_TRANSCRIPTIONS_PATH) +  "\\" + file_name.split(".")[0] + ".txt"
        write_transcription(text_filepath,transcribed_dialog)
