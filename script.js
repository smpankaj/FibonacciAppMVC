$(document).ready(function () {

    $("#runButton").click(function () {

        $.ajax({
            url: "/run-function",
            method: "POST",
            dataType: "json",

            success: function (response) {
                $("#result").text(response.message);
            },

            error: function (xhr, status, error) {
                console.log("HTTP Status:", xhr.status);
                console.log("Status:", status);
                console.log("Error:", error);
                console.log("Response:", xhr.responseText);

                $("#result").text(
                    "HTTP Error " + xhr.status + ": " + xhr.responseText
                );
            }
        });

    });

});