document.addEventListener("DOMContentLoaded", function () {

  const image = document.getElementById("parking-image");
  const overlay = document.getElementById("overlay");

  async function loadParkingData() {
    try {
      console.log("Updating...");

      // Get latest parking result
      const response = await fetch("http://127.0.0.1:5000/latest_result");
      const data = await response.json();

      // Get parking spot coordinates
      const spotsResponse = await fetch("http://127.0.0.1:5000/spots");
      const spotsData = await spotsResponse.json();

      // Clear previous boxes (så gamla rutor försvinner)
      overlay.innerHTML = "";

      // If no parking data exists yet, stop
      if (!data.spots) return;

      // Make sure image is loaded (annars fel scale)
      if (!image.naturalWidth) return;

      // Calculate scaling between original image and displayed image
      const scaleX = image.clientWidth / image.naturalWidth;
      const scaleY = image.clientHeight / image.naturalHeight;

      // Overlay size matchar bilden
      overlay.style.width = image.clientWidth + "px";
      overlay.style.height = image.clientHeight + "px";

      // Counters
      let total = 0;
      let free = 0;
      let occupied = 0;

      // Loop through each parking result
      for (let i = 0; i < data.spots.length; i++) {

        const resultSpot = data.spots[i];

        // Find matching coordinates
        const spotCoords = spotsData.spots.find(function (spot) {
          return spot.id === resultSpot.id;
        });

        if (!spotCoords) continue;


        // Count total
        total++;

        // Count free / occupied
        if (resultSpot.status === "occupied") {
          occupied++;
        } else {
          free++;
        }


        // Create box
        const box = document.createElement("div");
        box.style.position = "absolute";

        box.style.left = spotCoords.x1 * scaleX + "px";
        box.style.top = spotCoords.y1 * scaleY + "px";
        box.style.width = (spotCoords.x2 - spotCoords.x1) * scaleX + "px";
        box.style.height = (spotCoords.y2 - spotCoords.y1) * scaleY + "px";

        box.style.border = "2px solid white";

        // Color depending on status
        if (resultSpot.status === "occupied") {
          box.style.backgroundColor = "rgba(255,0,0,0.4)";
        } else {
          box.style.backgroundColor = "rgba(0,255,0,0.4)";
        }

        overlay.appendChild(box);
      }

      // 🆕 UPDATE TEXT IN HTML
      document.getElementById("total").innerText = total;
      document.getElementById("free").innerText = free;
      document.getElementById("occupied").innerText = occupied;

      // Refresh image to avoid cache (så ny bild alltid laddas)
      image.src = "http://127.0.0.1:5000/static/latest.jpg?cache=" + new Date().getTime();

    } catch (error) {
      console.error("Error loading parking data:", error);
    }
  }

  // Update every 2 seconds
  setInterval(loadParkingData, 2000);

  // Run once at start
  loadParkingData();

});