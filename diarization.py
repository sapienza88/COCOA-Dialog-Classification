# count the number of turns for each speaker (for balance plot)

HUGGINFACE_TOKEN = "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"
from pyannote.audio import Pipeline
from pydub import AudioSegment
import os
import speech_recognition as sr
from nltk.tokenize import word_tokenize
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    use_auth_token=HUGGINFACE_TOKEN)
dir_path = "C:\\Users\\SelimSoufargi\\Desktop\\wav_files_selected\\"
turn_taking = {}
identify_user_content = True
transcribe_wav_files = True
# needed to identify which is the user in a given wav file
correspondence_wav_user = {
    "wav_file_ids":
        ["X021.wav", "X022.wav", "X030.wav", "X031.wav", "X032.wav", "X033.wav", "X040.wav", "X041.wav", "X042.wav",
         "X050.wav", "X052.wav", "X053.wav", "X060.wav", "X061.wav"
            , "X062.wav", "X070.wav", "X072.wav", "X080.wav", "X081.wav", "X082.wav"
            , "X083.wav", "X084.wav", "X100.wav", "X101.wav", "X110.wav", "X111.wav", "X112.wav", "X113.wav",
         "X120.wav", "X121.wav", "X130.wav", "X131.wav", "X132.wav", "X133.wav", "X142.wav", "X150.wav", "X151.wav",
         "X152.wav", "X153.wav", "X154.wav", "X160.wav", "X162.wav", "X170.wav", "X171.wav", "X172.wav", "X180.wav",
         "X181.wav", "X191.wav", "X192.wav", "X200.wav", "X202.wav", "X210.wav", "X211.wav", "X212.wav", "X220.wav",
         "X221.wav", "X222.wav", "X223.wav", "X224.wav", "X230.wav", "X231.wav"],
    "user_as_speaker_id":
        ["SPEAKER_00", "SPEAKER_03", "SPEAKER_01", "SPEAKER_00", "SPEAKER_00", "SPEAKER_01", "SPEAKER_01", "SPEAKER_01",
         "SPEAKER_01", "SPEAKER_00", "SPEAKER_00", "SPEAKER_00", "SPEAKER_00", "SPEAKER_00"
            , "SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_01", "SPEAKER_00", "SPEAKER_02"
            , "SPEAKER_01", "SPEAKER_00", "SPEAKER_00", "SPEAKER_01", "SPEAKER_01", "SPEAKER_01", "SPEAKER_00",
         "SPEAKER_01", "SPEAKER_03", "SPEAKER_01", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01",
         "SPEAKER_01", "SPEAKER_00", "SPEAKER_00", "SPEAKER_00", "SPEAKER_00", "SPEAKER_03", "SPEAKER_00", "SPEAKER_01",
         "SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_01", "SPEAKER_01", "SPEAKER_00", "SPEAKER_02", "SPEAKER_01",
         "SPEAKER_00", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01",
         "SPEAKER_02", "SPEAKER_04"]}


r = sr.Recognizer()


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
    return sentence_tokens
if identify_user_content:
    for wav_file in os.listdir(dir_path):
        turn_taking = {}  # new dict for every dialog (manual analysis of the speakers)
        if wav_file.endswith(".wav"):
            diarization = pipeline(dir_path + wav_file)
            turns = {}
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                print("processing file " + str(wav_file))
                print(f"start={turn.start:.1f}s stop={turn.end:.1f}s speaker_{speaker}")
                if speaker in turns:
                    turns[speaker].append([turn.start, turn.end])
                else:
                    turns[speaker] = [[turn.start, turn.end]]

            # count the turns for every speaker
            # for key in turns.keys():
            #     turn_taking.update({key: len(turns[key])})
            # print(turn_taking)
            # print(wav_file)
            # segment the user speech files (step needed to get the text content of the user (not the robot) through the transcription step)
            audio = AudioSegment.from_wav(dir_path + wav_file)
            target_speaker_user_id = correspondence_wav_user.get("user_as_speaker_id")[
                correspondence_wav_user.get("wav_file_ids").index(wav_file)]
            for range_start_end in turns[target_speaker_user_id]:
                speaker_segment = audio[range_start_end[0]* 1000:range_start_end[1]* 1000]
                speaker_segment.export(
                    dir_path + "\\segmented_files\\" + wav_file.split(".")[0] + "temp_" + str(
                        target_speaker_user_id) + "_" + str(
                        range_start_end[0]) + "_" + str(range_start_end[1]) + ".wav", format="wav")
# transcribe the resulting .wav files of the user in order to enable their text classification by topic
if transcribe_wav_files:
    chunked_wav_files_user = dir_path + "\\segmented_files\\"
    for file_name in os.listdir(chunked_wav_files_user):
        abs_full_path = chunked_wav_files_user + file_name
        transcribed_dialog = transcribe(abs_full_path)
        text_filepath = dir_path+"\\transcriptions_segmented_files\\" + file_name.split(".")[0] + ".txt"
        f = open(text_filepath, "a")
        f.write(' '.join(transcribed_dialog))
        f.close()

