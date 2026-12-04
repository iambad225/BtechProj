/* BENCH-ONLY prototype. Verify EXG board supply, output and ADC range first.
 * No electrodes on a person during USB programming / bench measurements.
 * For a body-connected setup use a reviewed, battery-only isolated wireless node;
 * disconnect all USB, charger, scope and wired grounds before attaching electrodes.
 * This example is not a medical or safety-certified interlock.
 * Classic ESP32 ADC1 GPIO34 example; verify your own board/pin.
 */
#include <WiFi.h>
#include <WiFiUdp.h>
#include <math.h>
const char *SSID="YOUR_WIFI_SSID",*PASSWORD="YOUR_WIFI_PASSWORD";
IPAddress host(192,168,1,100); // replace with laptop LAN IP
const uint16_t PORT=4210;
const int ADC_PIN=34; // ADC1; verify 0..safe input range externally
WiFiUDP udp;
uint32_t seq=0;
void setup(){
 analogReadResolution(12);pinMode(ADC_PIN,INPUT);
 WiFi.mode(WIFI_STA);WiFi.begin(SSID,PASSWORD);
}
void loop(){
 const int N=100;double sum=0,sq=0;bool valid=true;
 uint32_t next=micros();
 for(int i=0;i<N;i++){
  while((int32_t)(micros()-next)<0)delayMicroseconds(20);
  if((int32_t)(micros()-next)>1000)valid=false;
  next+=1000;int v=analogRead(ADC_PIN);
  if(v<10||v>4085)valid=false;sum+=v;sq+=(double)v*v;
 }
 double rms=sqrt(fmax(0.0,sq/N-(sum/N)*(sum/N)));
 // Quality only checks clipping/sampling; not contact impedance or medical safety.
 if(WiFi.status()==WL_CONNECTED){
  char msg[80];snprintf(msg,sizeof(msg),"EXG,%lu,%.3f,%d\n",(unsigned long)seq,rms,valid?1:0);
  udp.beginPacket(host,PORT);udp.write((uint8_t*)msg,strlen(msg));udp.endPacket();
 }
 seq++;
}
