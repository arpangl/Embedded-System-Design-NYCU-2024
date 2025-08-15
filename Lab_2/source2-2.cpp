#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <linux/fb.h>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <sys/ioctl.h>
#include <unistd.h>
#include <termios.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <errno.h>
#include <ctime>
#include <sstream>

struct framebuffer_info
{
    uint32_t bits_per_pixel;    // depth of framebuffer
    uint32_t xres_virtual;      // how many pixels in a row in virtual screen
    uint32_t yres_virtual;      // how many rows in virtual screen
    uint32_t line_length;       // length of a line in bytes
};

struct framebuffer_info get_framebuffer_info(const char *framebuffer_device_path);
void set_nonblocking_input(bool enable);

int main(int argc, const char *argv[])
{
    // Variable to store the frame from the video stream
    cv::Mat frame;

    // Open video stream device (adjust the device ID as needed)
    cv::VideoCapture camera(2);

    // Check if video stream device is opened successfully
    if (!camera.isOpened())
    {
        std::cerr << "Could not open video device." << std::endl;
        return 1;
    }

    // Get info of the framebuffer
    framebuffer_info fb_info = get_framebuffer_info("/dev/fb0");

    // Open the framebuffer device
    int fbfd = open("/dev/fb0", O_RDWR);
    if (fbfd == -1)
    {
        std::cerr << "Cannot open framebuffer device." << std::endl;
        return 1;
    }

    // Set properties of the frame (e.g., 640x480 for 4:3 aspect ratio)
    camera.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    camera.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    // Set terminal to non-blocking input mode
    set_nonblocking_input(true);

    // Create screenshot directory if it doesn't exist
    const char *screenshot_dir = "/run/media/mmcblk1p1/screenshot";
    struct stat st = {0};
    if (stat(screenshot_dir, &st) == -1)
    {
        if (mkdir(screenshot_dir, 0777) == -1)
        {
            std::cerr << "Failed to create screenshot directory: " << strerror(errno) << std::endl;
            close(fbfd);
            set_nonblocking_input(false);
            return 1;
        }
    }

    // Variable to keep track of the number of screenshots taken
    int screenshot_count = 0;

    // Create a unique filename for the video file using current timestamp
    std::ostringstream video_filename;
    std::time_t now = std::time(0);
    video_filename << screenshot_dir << "/recording_" << now << ".avi";

    // Initialize VideoWriter to record the video input stream
    cv::VideoWriter video_writer;
    int codec = cv::VideoWriter::fourcc('M', 'J', 'P', 'G'); // You can choose any codec you prefer
    double fps = 10.0; // Frames per second
    cv::Size frame_size(camera.get(cv::CAP_PROP_FRAME_WIDTH), camera.get(cv::CAP_PROP_FRAME_HEIGHT));

    video_writer.open(video_filename.str(), codec, fps, frame_size, true);

    if (!video_writer.isOpened())
    {
        std::cerr << "Could not open the output video file for write: " << video_filename.str() << std::endl;
        close(fbfd);
        set_nonblocking_input(false);
        return 1;
    }

    std::cout << "Started recording to " << video_filename.str() << std::endl;

    while (true)
    {
        // Get video frame from stream
        camera >> frame;

        if (frame.empty())
        {
            std::cerr << "Failed to capture frame from camera." << std::endl;
            break;
        }

        // Write the frame to the video file
        video_writer.write(frame);

        // Get size of the video frame
        cv::Size frame_size = frame.size();
        int frame_width = frame_size.width;
        int frame_height = frame_size.height;

        // Calculate the scaling factor to fit the frame into framebuffer, keeping aspect ratio
        float scale_width = (float)fb_info.xres_virtual / frame_width;
        float scale_height = (float)fb_info.yres_virtual / frame_height;
        float scale = std::min(scale_width, scale_height);

        // Calculate the new size of the frame after scaling
        int new_width = frame_width * scale;
        int new_height = frame_height * scale;

        // Resize the frame
        cv::Mat resized_frame;
        cv::resize(frame, resized_frame, cv::Size(new_width, new_height));

        // Create a blank image with framebuffer size
        cv::Mat output_frame(fb_info.yres_virtual, fb_info.xres_virtual, frame.type(), cv::Scalar(0, 0, 0));

        // Copy the resized frame into the center of the output_frame
        int x_offset = (fb_info.xres_virtual - new_width) / 2;
        int y_offset = (fb_info.yres_virtual - new_height) / 2;
        resized_frame.copyTo(output_frame(cv::Rect(x_offset, y_offset, new_width, new_height)));

        // Transfer color space from BGR to BGR565 (16-bit image) to fit the requirement of the LCD
        cv::Mat bgr565_frame;
        cv::cvtColor(output_frame, bgr565_frame, cv::COLOR_BGR2BGR565);

        // Output the video frame to framebuffer row by row
        int bytes_per_pixel = fb_info.bits_per_pixel / 8;
        int bytes_per_line = fb_info.xres_virtual * bytes_per_pixel;

        for (int y = 0; y < fb_info.yres_virtual; y++)
        {
            // Move to the next write position of the framebuffer using lseek()
            off_t location = y * fb_info.line_length;
            lseek(fbfd, location, SEEK_SET);

            // Write to the framebuffer using write()
            write(fbfd, bgr565_frame.ptr(y), bytes_per_line);
        }

        // Check for key press without blocking
        int ch = getchar();
        if (ch == 'c')
        {
            // Capture and save the frame
            std::ostringstream filename;
            filename << screenshot_dir << "/screenshot_" << screenshot_count++ << ".bmp";
            cv::imwrite(filename.str(), frame);
            std::cout << "Screenshot saved: " << filename.str() << std::endl;
        }
        else if (ch == 'q')
        {
            // Exit the loop if 'q' is pressed
            std::cout << "Exiting the program." << std::endl;

            break;
        }
    }

    // Reset terminal to normal input mode
    set_nonblocking_input(false);

    // Release resources
    camera.release();
    video_writer.release();
    close(fbfd);

    return 0;
}

struct framebuffer_info get_framebuffer_info(const char *framebuffer_device_path)
{
    struct framebuffer_info fb_info;        // Used to return the required attrs.
    struct fb_var_screeninfo screen_info;   // To get variable screen info.
    struct fb_fix_screeninfo fix_info;      // To get fixed screen info.

    // Open device with Linux system call "open()"
    int fbfd = open(framebuffer_device_path, O_RDWR);
    if (fbfd == -1)
    {
        std::cerr << "Error opening framebuffer device." << std::endl;
        fb_info.bits_per_pixel = 0;
        fb_info.xres_virtual = 0;
        fb_info.yres_virtual = 0;
        fb_info.line_length = 0;
        return fb_info;
    }

    // Get variable screen info
    if (ioctl(fbfd, FBIOGET_VSCREENINFO, &screen_info) == -1)
    {
        std::cerr << "Error reading variable information from framebuffer device." << std::endl;
        close(fbfd);
        fb_info.bits_per_pixel = 0;
        fb_info.xres_virtual = 0;
        fb_info.yres_virtual = 0;
        fb_info.line_length = 0;
        return fb_info;
    }

    // Get fixed screen info
    if (ioctl(fbfd, FBIOGET_FSCREENINFO, &fix_info) == -1)
    {
        std::cerr << "Error reading fixed information from framebuffer device." << std::endl;
        close(fbfd);
        fb_info.bits_per_pixel = 0;
        fb_info.xres_virtual = 0;
        fb_info.yres_virtual = 0;
        fb_info.line_length = 0;
        return fb_info;
    }

    // Put the required attributes in variable "fb_info"
    fb_info.xres_virtual = screen_info.xres_virtual;
    fb_info.yres_virtual = screen_info.yres_virtual;
    fb_info.bits_per_pixel = screen_info.bits_per_pixel;
    fb_info.line_length = fix_info.line_length;

    close(fbfd);

    return fb_info;
}

void set_nonblocking_input(bool enable)
{
    static struct termios oldt, newt;

    if (enable)
    {
        // Save old terminal settings
        tcgetattr(STDIN_FILENO, &oldt);
        newt = oldt;

        // Disable canonical mode and echo
        newt.c_lflag &= ~(ICANON | ECHO);

        // Set minimum number of input bytes and timeout
        newt.c_cc[VMIN] = 0;
        newt.c_cc[VTIME] = 0;

        // Apply new terminal settings
        tcsetattr(STDIN_FILENO, TCSANOW, &newt);
    }
    else
    {
        // Restore old terminal settings
        tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
    }
}
