// usage: tts voiceId rate in.json outdir ; in.json = [{"id":..,"text":..}]
import AVFoundation
let a = CommandLine.arguments
let voice = AVSpeechSynthesisVoice(identifier: a[1])!
let rate = Float(a[2])!
let items = try! JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: a[3]))) as! [[String:String]]
let out = a[4]
let syn = AVSpeechSynthesizer()
func one(_ i:Int){
  if i >= items.count { exit(0) }
  let u = AVSpeechUtterance(string: items[i]["text"]!); u.voice = voice; u.rate = rate
  var f: AVAudioFile? = nil; var done=false; var n=0
  syn.write(u){ b in
    guard let p = b as? AVAudioPCMBuffer else {return}
    if p.frameLength == 0 { if !done {done=true; f=nil; print(items[i]["id"]!, n); fflush(stdout); DispatchQueue.main.async{one(i+1)}}; return }
    if f == nil { f = try! AVAudioFile(forWriting: URL(fileURLWithPath: out+"/"+items[i]["id"]!+".wav"), settings: [AVFormatIDKey:kAudioFormatLinearPCM,AVSampleRateKey:p.format.sampleRate,AVNumberOfChannelsKey:1,AVLinearPCMBitDepthKey:16,AVLinearPCMIsFloatKey:false], commonFormat:p.format.commonFormat, interleaved:p.format.isInterleaved) }
    try! f!.write(from:p); n += Int(p.frameLength)
  }
}
one(0)
RunLoop.main.run(until: Date(timeIntervalSinceNow: 900))
print("TIMEOUT")
