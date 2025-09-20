import React from "react";

const About: React.FC = () => {
  return (
    <div className="min-h-screen bg-gradient-to-br from-green-100 via-green-200 to-green-300 flex items-center justify-center px-6 py-12">
      <div className="max-w-4xl bg-white shadow-2xl rounded-2xl p-10 text-center">
        {/* Heading */}
        <h1 className="text-4xl md:text-5xl font-extrabold text-green-700 mb-6">
          About Us
        </h1>

        {/* Description */}
        <p className="text-lg md:text-xl text-gray-700 leading-relaxed mb-8">
          Welcome to <span className="font-semibold text-green-800">AgriSmart</span>, 
          your trusted companion in modern farming. Our mission is to empower 
          farmers with technology-driven solutions that improve crop yield, 
          optimize resources, and promote sustainable agriculture.  
          <br />
          <br />
          Using satellite insights, weather forecasting, and intelligent 
          recommendations, we aim to make precision farming accessible for 
          everyone.
        </p>

        {/* Get Started Button */}
        <div className="flex justify-center">
          <button
            className="px-8 py-3 bg-green-600 text-white font-semibold text-lg rounded-full shadow-lg hover:bg-green-700 hover:scale-105 transition-transform duration-300"
          >
            Get Started
          </button>
        </div>
      </div>
    </div>
  );
};

export default About;
