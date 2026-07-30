const SUPABASE_URL="https://tnkresrsiyrvdzzjmgyd.supabase.co";
const SUPABASE_KEY="sb_publishable_ruDrYSdkS0gIwz87zOWGow_mH_byFm2";
const API=`${SUPABASE_URL}/rest/v1/sensor_data?select=*&order=id.desc&limit=30`;

const chart=new Chart(document.getElementById("chart"),{
type:"line",
data:{labels:[],datasets:[
{label:"X",data:[],borderWidth:2},
{label:"Y",data:[],borderWidth:2},
{label:"Z",data:[],borderWidth:2}
]},
options:{responsive:true,animation:false}
});

async function loadData(){
 try{
  const res=await fetch(API,{
   headers:{
    apikey:SUPABASE_KEY,
    Authorization:"Bearer "+SUPABASE_KEY
   }
  });

  if(!res.ok){
    document.getElementById("status").textContent="Connection Error: "+res.status;
    console.log(await res.text());
    return;
  }

  const data=await res.json();

  document.getElementById("status").textContent="Connected";

  if(!data.length)return;

  ax.textContent=Number(data[0].ax).toFixed(3);
  ay.textContent=Number(data[0].ay).toFixed(3);
  az.textContent=Number(data[0].az).toFixed(3);

  chart.data.labels=[];
  chart.data.datasets.forEach(d=>d.data=[]);

  tableBody.innerHTML="";

  data.reverse().forEach(r=>{
    const t=new Date(r.created_at).toLocaleTimeString("en-IN",{timeZone:"Asia/Kolkata"});
    chart.data.labels.push(t);
    chart.data.datasets[0].data.push(r.ax);
    chart.data.datasets[1].data.push(r.ay);
    chart.data.datasets[2].data.push(r.az);

    tableBody.innerHTML+=`<tr><td>${t}</td><td>${Number(r.ax).toFixed(3)}</td><td>${Number(r.ay).toFixed(3)}</td><td>${Number(r.az).toFixed(3)}</td></tr>`;
  });

  chart.update();
 }catch(e){
   document.getElementById("status").textContent="Error";
   console.error(e);
 }
}

loadData();
setInterval(loadData,1000);
