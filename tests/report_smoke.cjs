const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM,args:['--no-sandbox','--no-zygote','--single-process']});
 try {
  const page=await browser.newPage(); const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  for(const width of [390,1280]){
   await page.setViewportSize({width,height:1020});
   await page.goto(pathToFileURL(path.resolve(process.argv[2])).href);
   assert.equal(await page.locator('#rmse').textContent(),'0.17°');
   assert.equal(await page.locator('#rows tr').count(),4);
   assert.equal(await page.locator('#angle-rows tr').count(),6);
   assert.match(await page.locator('#angle-rows tr').nth(4).textContent(),/48\/48/);
   await page.selectOption('#angle-snr','0');
   assert.match(await page.locator('#angle-rows tr').nth(2).textContent(),/0\.42°/);
   await page.selectOption('#angle-snr','19');
   assert.equal(await page.locator('#plot polyline').count(),4);
   if(width===1280&&process.argv[3])await page.screenshot({path:process.argv[3],fullPage:true});
   await page.selectOption('#scenario','coherent_echo');
   assert.equal(await page.locator('#rmse').textContent(),'2.60°');
   await page.selectOption('#method','bartlett');
   assert.equal(await page.locator('#method').inputValue(),'bartlett');
   await page.selectOption('#snr','10');
   assert.notEqual(await page.locator('#rmse').textContent(),'2.60°');
   assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth+1));
   console.log('PASS report interactions at '+width+' px');
  }
  assert.deepEqual(errors,[]);
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
